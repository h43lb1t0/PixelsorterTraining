using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using NumSharp;
using PixelsorterClassLib.Core;
using PixelsorterClassLib.Masks;
using Spectre.Console;
using Spectre.Console.Rendering;
using CoreImage = PixelsorterClassLib.Core.Image;

internal sealed class Program
{
    private const int VariationsPerImage = 7;
    private const int ArbitraryAngleWeight = 2;

    // Flip DefaultUseModel to true if you run without CLI flags and want model-guided generation by default.
    private const bool DefaultUseModel = false;
    private const int DefaultModelVariationsPerImage = 4; // e.g. 4 model-guided + 3 random exploration = 7 total
    private const int DefaultCandidates = 2000;
    private const string DefaultSortByPenalty = "Lightness=0.55"; // set to "none" to disable
    private const string DefaultTrainingDir = @"E:\Bilder\PixelsorterTraining";
    private const string DefaultInputDir = @"E:\Bilder\PixelsorterTraining\original2";
    private const string DefaultOutputDir = @"E:\Bilder\PixelsorterTraining\sorted";

    private static readonly HashSet<string> SupportedExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff", ".tga", ".pbm", ".qoi"
    };

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private static readonly JsonSerializerOptions WorkerJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    // All valid mask subsets the App allows (0, 1, or 2 masks; never all 3, never ChunkMask).
    private static readonly (bool Subject, bool Canny, bool Luminance)[] AllowedMaskCombinations =
    [
        (false, false, false),
        (true,  false, false),
        (false, true,  false),
        (false, false, true),
        (true,  true,  false),
        (true,  false, true),
        (false, true,  true)
    ];

    private static async Task Main(string[] args)
    {
        try
        {
            Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.BelowNormal;
        }
        catch
        {
            // Ignore if the OS does not allow lowering process priority.
        }

        if (!TryParseOptions(args, out var options, out var parseError))
        {
            if (parseError is not null)
            {
                Console.Error.WriteLine($"Error: {parseError}");
                Console.Error.WriteLine();
            }
            PrintUsage();
            return;
        }

        if (!Directory.Exists(options.InputDir))
        {
            Console.Error.WriteLine($"Input directory does not exist: {options.InputDir}");
            return;
        }

        Directory.CreateDirectory(options.OutputDir);

        var allImageFiles = Directory.EnumerateFiles(options.InputDir)
            .Where(path => SupportedExtensions.Contains(Path.GetExtension(path)))
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        if (allImageFiles.Length == 0)
        {
            Console.WriteLine($"No supported images found in: {options.InputDir}");
            return;
        }

        var imageFiles = allImageFiles
            .Where(path => !AllVariationsExist(options.OutputDir, Path.GetFileNameWithoutExtension(path)))
            .ToArray();

        int skippedCount = allImageFiles.Length - imageFiles.Length;
        if (imageFiles.Length == 0)
        {
            AnsiConsole.MarkupLine(
                $"All [bold]{allImageFiles.Length}[/] image(s) already have all [bold]{VariationsPerImage}[/] variations in output directory. Nothing to do.");
            return;
        }

        var sortCriteria = SortBy.GetAllSortingCriteria();
        var sortByNames = sortCriteria.Keys.ToArray();
        var validSortBy = new HashSet<string>(sortByNames, StringComparer.Ordinal);

        var allDirections = Enum.GetValues<SortDirections>();
        var noMaskDirections = allDirections
            .Where(d => !d.ToString().Contains("mask", StringComparison.OrdinalIgnoreCase))
            .ToArray();

        var backgroundMasker = new BackgroundMask();
        var cannyMasker = new CannyMask();
        var luminanceMasker = new LuminanceMask();

        if (!backgroundMasker.IsReadyToUse)
        {
            await AnsiConsole.Status()
                .StartAsync("Downloading subject segmentation model...", async _ =>
                {
                    await backgroundMasker.DownloadModel();
                });
        }

        int modelCount = options.UseModel ? Math.Clamp(options.ModelCount, 0, VariationsPerImage) : 0;
        int randomCount = VariationsPerImage - modelCount;

        await using PythonParamPredictor? predictor = modelCount > 0
            ? await StartPredictorAsync(options)
            : null;

        if (modelCount > 0 && predictor is null)
        {
            return;
        }

        var rng = Random.Shared;
        int totalVariations = imageFiles.Length * VariationsPerImage;

        string penaltyNote = !string.IsNullOrWhiteSpace(options.SortByPenalty) &&
                             !string.Equals(options.SortByPenalty, "none", StringComparison.OrdinalIgnoreCase)
            ? $", penalty [bold]{Markup.Escape(options.SortByPenalty)}[/]"
            : string.Empty;

        string modeSummary = modelCount > 0
            ? $"[bold]{modelCount}[/] model-guided + [bold]{randomCount}[/] random variations each (shuffled{penaltyNote})"
            : $"[bold]{VariationsPerImage}[/] random variations each";

        AnsiConsole.MarkupLine(
            skippedCount > 0
                ? $"Found [bold]{allImageFiles.Length}[/] image(s): skipping [bold]{skippedCount}[/] already complete, processing [bold]{imageFiles.Length}[/] with {modeSummary} ([bold]{totalVariations}[/] total)."
                : $"Found [bold]{imageFiles.Length}[/] image(s). Generating {modeSummary} ([bold]{totalVariations}[/] total).");

        await AnsiConsole.Progress()
            .AutoClear(false)
            .HideCompleted(false)
            .Columns(
                new SpinnerColumn(),
                new TaskDescriptionColumn(),
                new ProgressBarColumn(),
                new PercentageColumn(),
                new ItemsCountColumn(),
                new ElapsedTimeColumn(),
                new RemainingTimeColumn())
            .StartAsync(async ctx =>
            {
                var overallTask = ctx.AddTask($"[green]Overall (0/{imageFiles.Length} imgs)[/]", maxValue: totalVariations);
                var imageTask = ctx.AddTask("[cyan]Waiting...[/]", maxValue: VariationsPerImage);

                for (int fileIndex = 0; fileIndex < imageFiles.Length; fileIndex++)
                {
                    var imagePath = imageFiles[fileIndex];
                    var sourceFileName = Path.GetFileName(imagePath);
                    var baseName = Path.GetFileNameWithoutExtension(imagePath);

                    overallTask.Description = $"[green]Overall ({fileIndex + 1}/{imageFiles.Length} imgs)[/]";
                    imageTask.Description = $"[cyan]{Markup.Escape(sourceFileName)}[/]";
                    imageTask.Value = 0;

                    NDArray? sourceImageData = null;
                    try
                    {
                        sourceImageData = CoreImage.LoadImage(imagePath);

                        var plannedVariations = await BuildVariationsForImageAsync(
                            imagePath,
                            sourceFileName,
                            baseName,
                            modelCount,
                            predictor,
                            rng,
                            validSortBy,
                            sortByNames,
                            allDirections,
                            noMaskDirections);

                        for (int i = 0; i < plannedVariations.Count; i++)
                        {
                            var variation = plannedVariations[i];
                            var outputBaseName = $"{baseName}_var{variation.VariationIndex:D2}";
                            var outputImagePath = Path.Combine(options.OutputDir, $"{outputBaseName}.png");
                            var outputJsonPath = Path.Combine(options.OutputDir, $"{outputBaseName}.json");

                            try
                            {
                                using var mask = await BuildMaskAsync(
                                    imagePath,
                                    variation.Masks,
                                    backgroundMasker,
                                    cannyMasker,
                                    luminanceMasker);

                                var criterion = sortCriteria[variation.SortBy];
                                var direction = Enum.Parse<SortDirections>(variation.Direction);
                                var angle = variation.ArbitraryAngle ?? -1f;

                                using var sortedData = Sorter.SortImage(
                                    sourceImageData,
                                    criterion,
                                    direction,
                                    mask,
                                    angle);

                                CoreImage.SaveImage(sortedData, outputImagePath);
                                sortedData.Dispose();

                                var json = JsonSerializer.Serialize(variation, JsonOptions);
                                await File.WriteAllTextAsync(outputJsonPath, json);
                            }
                            catch (Exception ex)
                            {
                                AnsiConsole.MarkupLine($"[red]Error on {Markup.Escape(outputBaseName)}: {Markup.Escape(ex.Message)}[/]");
                            }
                            finally
                            {
                                imageTask.Increment(1);
                                overallTask.Increment(1);
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        AnsiConsole.MarkupLine($"[red]Failed to load {Markup.Escape(sourceFileName)}: {Markup.Escape(ex.Message)}[/]");
                        var remainingForImage = VariationsPerImage - imageTask.Value;
                        if (remainingForImage > 0)
                        {
                            imageTask.Increment(remainingForImage);
                            overallTask.Increment(remainingForImage);
                        }
                    }
                    finally
                    {
                        sourceImageData?.Dispose();
                    }
                }
            });

        AnsiConsole.MarkupLine("[bold green]Done.[/]");
    }

    private static async Task<PythonParamPredictor?> StartPredictorAsync(CliOptions options)
    {
        var scriptPath = Path.Combine(options.TrainingDir, "predict_params.py");
        if (!File.Exists(scriptPath))
        {
            AnsiConsole.MarkupLine(
                $"[red]Cannot find predict_params.py in training dir: {Markup.Escape(options.TrainingDir)}[/]");
            return null;
        }

        try
        {
            return await AnsiConsole.Status()
                .StartAsync("Starting Python parameter recommender (predict_params.py --worker)...", async _ =>
                {
                    return await PythonParamPredictor.StartAsync(
                        options.UvExecutable,
                        options.TrainingDir,
                        options.Candidates,
                        options.Diverse,
                        options.UseInt8,
                        options.SortByPenalty);
                });
        }
        catch (Exception ex)
        {
            AnsiConsole.MarkupLine($"[red]Failed to start Python recommender: {Markup.Escape(ex.Message)}[/]");
            return null;
        }
    }

    private static async Task<List<VariationParameters>> BuildVariationsForImageAsync(
        string imagePath,
        string sourceFileName,
        string baseName,
        int modelCount,
        PythonParamPredictor? predictor,
        Random rng,
        IReadOnlySet<string> validSortBy,
        string[] sortByNames,
        SortDirections[] allDirections,
        SortDirections[] noMaskDirections)
    {
        var drafts = new List<VariationParameters>(VariationsPerImage);

        if (predictor is not null && modelCount > 0)
        {
            try
            {
                var predicted = await predictor.PredictAsync(imagePath, modelCount);
                foreach (var item in predicted)
                {
                    if (drafts.Count >= modelCount)
                    {
                        break;
                    }

                    if (TryBuildFromPredicted(item, sourceFileName, validSortBy, out var variation))
                    {
                        drafts.Add(variation);
                    }
                }
            }
            catch (Exception ex)
            {
                AnsiConsole.MarkupLine(
                    $"[yellow]Model prediction failed for {Markup.Escape(sourceFileName)} ({Markup.Escape(ex.Message)}); falling back to random.[/]");
            }
        }

        // Fill remaining slots (exploration + fallback if fewer than modelCount succeeded) with random variations.
        while (drafts.Count < VariationsPerImage)
        {
            drafts.Add(GenerateRandomVariation(
                rng,
                sourceFileName,
                string.Empty,
                0,
                sortByNames,
                allDirections,
                noMaskDirections));
        }

        // Shuffle so model-guided and random variations appear in random order during blind tier rating.
        for (int i = drafts.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (drafts[i], drafts[j]) = (drafts[j], drafts[i]);
        }

        var finalized = new List<VariationParameters>(drafts.Count);
        for (int i = 0; i < drafts.Count; i++)
        {
            int v = i + 1;
            string outputImageName = $"{baseName}_var{v:D2}.png";
            finalized.Add(drafts[i] with
            {
                OutputImage = outputImageName,
                VariationIndex = v
            });
        }

        return finalized;
    }

    private static bool TryBuildFromPredicted(
        PredictedParamsDto dto,
        string sourceFileName,
        IReadOnlySet<string> validSortBy,
        out VariationParameters variation)
    {
        variation = null!;

        if (string.IsNullOrWhiteSpace(dto.SortBy) || !validSortBy.Contains(dto.SortBy))
        {
            return false;
        }

        if (string.IsNullOrWhiteSpace(dto.Direction) || !Enum.TryParse<SortDirections>(dto.Direction, out var direction))
        {
            return false;
        }

        var rawMasks = dto.Masks ?? new PredictedMasksDto();
        bool useSubject = rawMasks.UseSubjectMask && rawMasks.Subject is not null;
        bool useCanny = rawMasks.UseCannyMask && rawMasks.Canny is not null;
        bool useLuminance = rawMasks.UseLuminanceMask && rawMasks.Luminance is not null;
        int maskCount = (useSubject ? 1 : 0) + (useCanny ? 1 : 0) + (useLuminance ? 1 : 0);

        // Enforce PixelsorterApp constraints: never all 3 masks, IntoMask requires >= 1 mask.
        if (maskCount > 2)
        {
            return false;
        }
        if (maskCount == 0 && direction.ToString().Contains("mask", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        SubjectMaskParameters? subjectParams = useSubject
            ? new SubjectMaskParameters(
                DetectionSensitivity: MathF.Round(Math.Clamp(rawMasks.Subject!.DetectionSensitivity, 1f, 99.99f), 2),
                Padding: Math.Clamp(rawMasks.Subject.Padding, 1, 100),
                Inverted: maskCount == 1 && rawMasks.Subject.Inverted)
            : null;

        CannyMaskParameters? cannyParams = useCanny
            ? new CannyMaskParameters(
                ThresholdPercent: Math.Clamp(rawMasks.Canny!.ThresholdPercent, 1, 99))
            : null;

        LuminanceMaskParameters? luminanceParams = useLuminance
            ? new LuminanceMaskParameters(
                ThresholdPercent: Math.Clamp(rawMasks.Luminance!.ThresholdPercent, 1, 99),
                Inverted: maskCount == 1 && rawMasks.Luminance.Inverted)
            : null;

        string? combinationMode = maskCount == 2
            ? (string.Equals(rawMasks.CombinationMode, "Subtract", StringComparison.OrdinalIgnoreCase) ? "Subtract" : "Add")
            : null;

        float? arbitraryAngle = direction == SortDirections.ArbitraryAngle
            ? MathF.Round(((dto.ArbitraryAngle ?? 0f) % 360f + 360f) % 360f, 2)
            : null;

        variation = new VariationParameters(
            SourceImage: sourceFileName,
            OutputImage: string.Empty,
            VariationIndex: 0,
            SortBy: dto.SortBy,
            Direction: direction.ToString(),
            ArbitraryAngle: arbitraryAngle,
            Masks: new MaskParameters(
                UseSubjectMask: useSubject,
                UseCannyMask: useCanny,
                UseLuminanceMask: useLuminance,
                CombinationMode: combinationMode,
                Subject: subjectParams,
                Canny: cannyParams,
                Luminance: luminanceParams));
        return true;
    }

    private static bool TryParseOptions(string[] args, out CliOptions options, out string? error)
    {
        error = null;
        string inputDir = DefaultInputDir;
        string outputDir = DefaultOutputDir;
        bool useModel = DefaultUseModel;
        int modelCount = DefaultModelVariationsPerImage;
        string trainingDir = DefaultTrainingDir;
        int candidates = DefaultCandidates;
        bool diverse = true;
        bool useInt8 = false;
        string? sortByPenalty = DefaultSortByPenalty;
        string uvExecutable = "uv";

        var positionals = new List<string>(2);

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg)
            {
                case "-h":
                case "--help":
                    options = null!;
                    return false;
                case "--use-model":
                    useModel = true;
                    break;
                case "--no-model":
                    useModel = false;
                    break;
                case "--model-count":
                    if (i + 1 >= args.Length || !int.TryParse(args[++i], out modelCount) || modelCount < 0 || modelCount > VariationsPerImage)
                    {
                        options = null!;
                        error = $"--model-count requires an integer between 0 and {VariationsPerImage}.";
                        return false;
                    }
                    useModel = modelCount > 0;
                    break;
                case "--training-dir":
                    if (i + 1 >= args.Length)
                    {
                        options = null!;
                        error = "--training-dir requires a directory path.";
                        return false;
                    }
                    trainingDir = args[++i];
                    break;
                case "--candidates":
                    if (i + 1 >= args.Length || !int.TryParse(args[++i], out candidates) || candidates < 1)
                    {
                        options = null!;
                        error = "--candidates requires a positive integer.";
                        return false;
                    }
                    break;
                case "--no-diverse":
                    diverse = false;
                    break;
                case "--int8":
                    useInt8 = true;
                    break;
                case "--sort-by-penalty":
                    if (i + 1 >= args.Length)
                    {
                        options = null!;
                        error = "--sort-by-penalty requires a spec like Lightness=0.55 (or 'none' to disable).";
                        return false;
                    }
                    sortByPenalty = args[++i];
                    break;
                case "--uv":
                    if (i + 1 >= args.Length)
                    {
                        options = null!;
                        error = "--uv requires an executable path.";
                        return false;
                    }
                    uvExecutable = args[++i];
                    break;
                default:
                    if (arg.StartsWith("--", StringComparison.Ordinal))
                    {
                        options = null!;
                        error = $"Unknown option: {arg}";
                        return false;
                    }
                    positionals.Add(arg);
                    break;
            }
        }

        if (positionals.Count > 0)
        {
            inputDir = positionals[0];
        }
        if (positionals.Count > 1)
        {
            outputDir = positionals[1];
        }
        if (positionals.Count > 2)
        {
            options = null!;
            error = $"Unexpected extra positional argument: {positionals[2]}";
            return false;
        }

        options = new CliOptions(
            InputDir: inputDir,
            OutputDir: outputDir,
            UseModel: useModel,
            ModelCount: modelCount,
            TrainingDir: trainingDir,
            Candidates: candidates,
            Diverse: diverse,
            UseInt8: useInt8,
            SortByPenalty: sortByPenalty,
            UvExecutable: uvExecutable);
        return true;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: ConsoleApp [inputDir] [outputDir] [options]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine($"  --use-model               Use predict_params.py to generate model-guided variations (default: {DefaultUseModel})");
        Console.WriteLine("  --no-model                Force purely random variations");
        Console.WriteLine($"  --model-count <0..{VariationsPerImage}>      Number of model-guided variations per image; rest are random (default: {DefaultModelVariationsPerImage})");
        Console.WriteLine($"  --sort-by-penalty <spec>  Subtract score penalty from sortBy mode(s), e.g. Lightness=0.55 or 'none' (default: {DefaultSortByPenalty})");
        Console.WriteLine($"  --training-dir <dir>      Directory containing predict_params.py & artifacts (default: {DefaultTrainingDir})");
        Console.WriteLine($"  --candidates <N>          Stage-1 candidate count for predict_params.py (default: {DefaultCandidates})");
        Console.WriteLine("  --no-diverse              Disable sortBy diversity when selecting model suggestions");
        Console.WriteLine("  --int8                    Use encoder_int8.onnx in predict_params.py for faster CPU inference");
        Console.WriteLine("  --uv <path>               Path to uv executable (default: uv)");
        Console.WriteLine("  -h, --help                Show this help");
    }

    private static bool AllVariationsExist(string outputDir, string baseName)
    {
        for (int v = 1; v <= VariationsPerImage; v++)
        {
            var outputBaseName = $"{baseName}_var{v:D2}";
            if (!File.Exists(Path.Combine(outputDir, $"{outputBaseName}.json")))
            {
                return false;
            }
        }

        return true;
    }

    private sealed class ItemsCountColumn : ProgressColumn
    {
        public override IRenderable Render(RenderOptions options, ProgressTask task, TimeSpan deltaTime)
        {
            return new Markup($"[grey]{(long)task.Value}/{(long)task.MaxValue}[/]");
        }
    }

    private static SortDirections PickDirection(Random rng, SortDirections[] allowedDirections)
    {
        int totalWeight = 0;
        foreach (var dir in allowedDirections)
        {
            totalWeight += dir == SortDirections.ArbitraryAngle ? ArbitraryAngleWeight : 1;
        }

        int roll = rng.Next(totalWeight);
        foreach (var dir in allowedDirections)
        {
            int weight = dir == SortDirections.ArbitraryAngle ? ArbitraryAngleWeight : 1;
            if (roll < weight)
            {
                return dir;
            }
            roll -= weight;
        }

        return allowedDirections[^1];
    }

    private static VariationParameters GenerateRandomVariation(
        Random rng,
        string sourceImage,
        string outputImage,
        int variationIndex,
        string[] sortByNames,
        SortDirections[] allDirections,
        SortDirections[] noMaskDirections)
    {
        var (useSubject, useCanny, useLuminance) = AllowedMaskCombinations[rng.Next(AllowedMaskCombinations.Length)];
        int maskCount = (useSubject ? 1 : 0) + (useCanny ? 1 : 0) + (useLuminance ? 1 : 0);

        // Matches MainPageViewModel: ShowWhatToSortSubject / ShowWhatToSortLum are only shown when a single mask is active.
        SubjectMaskParameters? subjectParams = useSubject
            ? new SubjectMaskParameters(
                DetectionSensitivity: MathF.Round(1f + rng.NextSingle() * (99.99f - 1f), 2),
                Padding: rng.Next(1, 101),
                Inverted: maskCount == 1 && rng.Next(2) == 1)
            : null;

        // Matches CannyMaskOptionsView: slider range 1..99 (int percent).
        CannyMaskParameters? cannyParams = useCanny
            ? new CannyMaskParameters(ThresholdPercent: rng.Next(1, 100))
            : null;

        // Matches LuminanceMaskView: slider range 1..99 (int percent).
        LuminanceMaskParameters? luminanceParams = useLuminance
            ? new LuminanceMaskParameters(
                ThresholdPercent: rng.Next(1, 100),
                Inverted: maskCount == 1 && rng.Next(2) == 1)
            : null;

        // Matches MaskCombinationView: only shown when 2 masks are enabled.
        string? combinationMode = maskCount == 2
            ? (rng.Next(2) == 0 ? "Subtract" : "Add")
            : null;

        // Matches MainPageViewModel.RefreshSortDirectionOptions: IntoMask is only allowed when at least 1 mask is enabled.
        var allowedDirections = maskCount > 0 ? allDirections : noMaskDirections;
        var direction = PickDirection(rng, allowedDirections);

        // Matches MainPage.xaml angle slider: 0..360 rounded to 2 decimal places.
        float? arbitraryAngle = direction == SortDirections.ArbitraryAngle
            ? MathF.Round(rng.NextSingle() * 360f, 2)
            : null;

        var sortBy = sortByNames[rng.Next(sortByNames.Length)];

        return new VariationParameters(
            SourceImage: sourceImage,
            OutputImage: outputImage,
            VariationIndex: variationIndex,
            SortBy: sortBy,
            Direction: direction.ToString(),
            ArbitraryAngle: arbitraryAngle,
            Masks: new MaskParameters(
                UseSubjectMask: useSubject,
                UseCannyMask: useCanny,
                UseLuminanceMask: useLuminance,
                CombinationMode: combinationMode,
                Subject: subjectParams,
                Canny: cannyParams,
                Luminance: luminanceParams));
    }

    /// <summary>
    /// Mirrors PixelsorterApp.Services.ImageProcessingService.BuildMaskAsync mask ordering and combination logic.
    /// </summary>
    private static async Task<NDArray?> BuildMaskAsync(
        string imagePath,
        MaskParameters maskParams,
        BackgroundMask backgroundMasker,
        CannyMask cannyMasker,
        LuminanceMask luminanceMasker)
    {
        if (!maskParams.UseSubjectMask && !maskParams.UseCannyMask && !maskParams.UseLuminanceMask)
        {
            return null;
        }

        var masks = new List<(NDArray Normal, NDArray Inverted)>(2);
        try
        {
            if (maskParams.UseSubjectMask && maskParams.Subject is { } subject)
            {
                var (normal, inverted) = await backgroundMasker.GetMaskAsync(
                    imagePath,
                    new BackgroundMaskOptions(subject.Padding, subject.DetectionSensitivity / 100f));

                masks.Add(subject.Inverted ? (inverted, normal) : (normal, inverted));
            }

            if (maskParams.UseCannyMask && maskParams.Canny is { } canny)
            {
                var (normal, inverted) = await cannyMasker.GetMaskAsync(
                    imagePath,
                    new CannyMaskOptions(canny.ThresholdPercent / 100f));

                masks.Add((normal, inverted));
            }

            if (maskParams.UseLuminanceMask && maskParams.Luminance is { } lum)
            {
                var (normal, inverted) = await luminanceMasker.GetMaskAsync(
                    imagePath,
                    new LuminanceMaskOptions(lum.ThresholdPercent / 100f));

                masks.Add(lum.Inverted ? (inverted, normal) : (normal, inverted));
            }

            if (masks.Count == 0)
            {
                return null;
            }

            if (masks.Count == 1)
            {
                masks[0].Inverted.Dispose();
                return masks[0].Normal;
            }

            bool useSubtract = string.Equals(maskParams.CombinationMode, "Subtract", StringComparison.OrdinalIgnoreCase);
            var combined = useSubtract
                ? MaskCombiner.SubtractMasks(masks[0].Normal, masks[1].Inverted)
                : MaskCombiner.AddMasks(masks[0].Normal, masks[1].Normal);

            foreach (var (normal, inverted) in masks)
            {
                normal.Dispose();
                inverted.Dispose();
            }

            return combined;
        }
        catch
        {
            foreach (var (normal, inverted) in masks)
            {
                normal.Dispose();
                inverted.Dispose();
            }

            throw;
        }
    }

    /// <summary>
    /// Keeps a single persistent `uv run python -u predict_params.py --worker` process alive
    /// across the whole batch so ONNX models are loaded only once.
    /// </summary>
    private sealed class PythonParamPredictor : IAsyncDisposable
    {
        private readonly Process _process;
        private readonly StreamWriter _stdin;
        private readonly StreamReader _stdout;
        private readonly Queue<string> _stderrTail = new();
        private readonly object _stderrLock = new();
        private readonly Task _stderrPump;

        private PythonParamPredictor(Process process)
        {
            _process = process;
            _stdin = process.StandardInput;
            _stdout = process.StandardOutput;
            _stderrPump = Task.Run(async () =>
            {
                while (await process.StandardError.ReadLineAsync() is { } line)
                {
                    lock (_stderrLock)
                    {
                        if (_stderrTail.Count >= 20)
                        {
                            _stderrTail.Dequeue();
                        }
                        _stderrTail.Enqueue(line);
                    }
                }
            });
        }

        public static async Task<PythonParamPredictor> StartAsync(
            string uvExecutable,
            string trainingDir,
            int candidates,
            bool diverse,
            bool useInt8,
            string? sortByPenalty)
        {
            var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            var psi = new ProcessStartInfo
            {
                FileName = uvExecutable,
                WorkingDirectory = trainingDir,
                UseShellExecute = false,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardInputEncoding = utf8NoBom,
                StandardOutputEncoding = utf8NoBom,
                StandardErrorEncoding = utf8NoBom,
                CreateNoWindow = true
            };

            psi.ArgumentList.Add("run");
            psi.ArgumentList.Add("python");
            psi.ArgumentList.Add("-u");
            psi.ArgumentList.Add("predict_params.py");
            psi.ArgumentList.Add("--worker");
            psi.ArgumentList.Add("--candidates");
            psi.ArgumentList.Add(candidates.ToString());
            if (!diverse)
            {
                psi.ArgumentList.Add("--no-diverse");
            }
            if (useInt8)
            {
                psi.ArgumentList.Add("--int8");
            }
            if (!string.IsNullOrWhiteSpace(sortByPenalty) &&
                !string.Equals(sortByPenalty, "none", StringComparison.OrdinalIgnoreCase))
            {
                psi.ArgumentList.Add("--sort-by-penalty");
                psi.ArgumentList.Add(sortByPenalty);
            }

            var process = Process.Start(psi)
                ?? throw new InvalidOperationException($"Failed to launch '{uvExecutable}'.");

            var predictor = new PythonParamPredictor(process);
            try
            {
                string? readyLine = await predictor._stdout.ReadLineAsync();
                if (readyLine is null)
                {
                    await predictor._stderrPump;
                    throw new InvalidOperationException(
                        $"Worker exited before ready signal. Stderr: {predictor.GetRecentStderr()}");
                }

                using var doc = JsonDocument.Parse(readyLine);
                if (!doc.RootElement.TryGetProperty("ready", out var readyProp) || !readyProp.GetBoolean())
                {
                    throw new InvalidOperationException($"Unexpected worker startup line: {readyLine}");
                }

                return predictor;
            }
            catch
            {
                await predictor.DisposeAsync();
                throw;
            }
        }

        public async Task<List<PredictedParamsDto>> PredictAsync(string imagePath, int topK)
        {
            string requestJson = JsonSerializer.Serialize(new
            {
                image = Path.GetFullPath(imagePath),
                top_k = topK
            });

            await _stdin.WriteLineAsync(requestJson);
            await _stdin.FlushAsync();

            string? responseLine = await _stdout.ReadLineAsync();
            if (responseLine is null)
            {
                throw new InvalidOperationException(
                    $"Python worker exited unexpectedly. Stderr: {GetRecentStderr()}");
            }

            var response = JsonSerializer.Deserialize<WorkerResponseDto>(responseLine, WorkerJsonOptions)
                ?? throw new InvalidOperationException("Empty response from Python worker.");

            if (!response.Ok)
            {
                throw new InvalidOperationException(response.Error ?? "Unknown error in predict_params.py");
            }

            var output = new List<PredictedParamsDto>();
            if (response.Results is not null)
            {
                foreach (var item in response.Results)
                {
                    if (item.Params is not null)
                    {
                        output.Add(item.Params);
                    }
                }
            }
            return output;
        }

        private string GetRecentStderr()
        {
            lock (_stderrLock)
            {
                return _stderrTail.Count == 0 ? "(empty)" : string.Join(" | ", _stderrTail);
            }
        }

        public async ValueTask DisposeAsync()
        {
            try
            {
                _stdin.Close();
            }
            catch
            {
                // Ignore if already closed.
            }

            try
            {
                using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(3));
                await _process.WaitForExitAsync(cts.Token);
            }
            catch
            {
                try
                {
                    if (!_process.HasExited)
                    {
                        _process.Kill(entireProcessTree: true);
                    }
                }
                catch
                {
                    // Ignore termination failures.
                }
            }

            try
            {
                await _stderrPump;
            }
            catch
            {
                // Ignore pump errors on shutdown.
            }

            _process.Dispose();
        }
    }

    private sealed record CliOptions(
        string InputDir,
        string OutputDir,
        bool UseModel,
        int ModelCount,
        string TrainingDir,
        int Candidates,
        bool Diverse,
        bool UseInt8,
        string? SortByPenalty,
        string UvExecutable);

    private sealed class WorkerResponseDto
    {
        public bool Ok { get; set; }
        public string? Error { get; set; }
        public List<WorkerResultItemDto>? Results { get; set; }
    }

    private sealed class WorkerResultItemDto
    {
        public int Rank { get; set; }
        public float Score { get; set; }
        public PredictedParamsDto? Params { get; set; }
    }

    private sealed class PredictedParamsDto
    {
        public string? SortBy { get; set; }
        public string? Direction { get; set; }
        public float? ArbitraryAngle { get; set; }
        public PredictedMasksDto? Masks { get; set; }
    }

    private sealed class PredictedMasksDto
    {
        public bool UseSubjectMask { get; set; }
        public bool UseCannyMask { get; set; }
        public bool UseLuminanceMask { get; set; }
        public string? CombinationMode { get; set; }
        public SubjectMaskParameters? Subject { get; set; }
        public CannyMaskParameters? Canny { get; set; }
        public LuminanceMaskParameters? Luminance { get; set; }
    }

    private sealed record VariationParameters(
        string SourceImage,
        string OutputImage,
        int VariationIndex,
        string SortBy,
        string Direction,
        float? ArbitraryAngle,
        MaskParameters Masks);

    private sealed record MaskParameters(
        bool UseSubjectMask,
        bool UseCannyMask,
        bool UseLuminanceMask,
        string? CombinationMode,
        SubjectMaskParameters? Subject,
        CannyMaskParameters? Canny,
        LuminanceMaskParameters? Luminance);

    private sealed record SubjectMaskParameters(
        float DetectionSensitivity,
        int Padding,
        bool Inverted);

    private sealed record CannyMaskParameters(
        int ThresholdPercent);

    private sealed record LuminanceMaskParameters(
        int ThresholdPercent,
        bool Inverted);
}
