using System.Diagnostics;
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

        var inputDir = args.Length > 0 ? args[0] : @"E:\Bilder\PixelsorterTraining\original";
        var outputDir = args.Length > 1 ? args[1] : @"E:\Bilder\PixelsorterTraining\sorted";

        if (!Directory.Exists(inputDir))
        {
            Console.Error.WriteLine($"Input directory does not exist: {inputDir}");
            return;
        }

        Directory.CreateDirectory(outputDir);

        var allImageFiles = Directory.EnumerateFiles(inputDir)
            .Where(path => SupportedExtensions.Contains(Path.GetExtension(path)))
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        if (allImageFiles.Length == 0)
        {
            Console.WriteLine($"No supported images found in: {inputDir}");
            return;
        }

        var imageFiles = allImageFiles
            .Where(path => !AllVariationsExist(outputDir, Path.GetFileNameWithoutExtension(path)))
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

        var rng = Random.Shared;
        int totalVariations = imageFiles.Length * VariationsPerImage;

        AnsiConsole.MarkupLine(
            skippedCount > 0
                ? $"Found [bold]{allImageFiles.Length}[/] image(s): skipping [bold]{skippedCount}[/] already complete, processing [bold]{imageFiles.Length}[/] ([bold]{totalVariations}[/] variations)."
                : $"Found [bold]{imageFiles.Length}[/] image(s). Generating [bold]{VariationsPerImage}[/] random variations each ([bold]{totalVariations}[/] total).");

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

                        for (int v = 1; v <= VariationsPerImage; v++)
                        {
                            var outputBaseName = $"{baseName}_var{v:D2}";
                            var outputImagePath = Path.Combine(outputDir, $"{outputBaseName}.png");
                            var outputJsonPath = Path.Combine(outputDir, $"{outputBaseName}.json");

                            var variation = GenerateRandomVariation(
                                rng,
                                sourceFileName,
                                Path.GetFileName(outputImagePath),
                                v,
                                sortByNames,
                                allDirections,
                                noMaskDirections);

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
