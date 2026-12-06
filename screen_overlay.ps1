# Project-local Windows PowerShell 5.1 worker. Stdin: native width + 2 fixed-size
# Gray8 edge-band pairs. Stdout: exactly two (bitset:uint8, displayed-seconds-plus-one:uint32)
# records, never OCR text. The caller supplies its constant public word vocabulary.
param([string]$Vocabulary)
$ErrorActionPreference = 'Stop'
try {
    $labels = $Vocabulary.Split(',')
    if ($labels.Count -ne 5) { exit 1 }
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
    $null = [Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and
        $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    $asTask = $asTask.MakeGenericMethod([Windows.Media.Ocr.OcrResult])
    $engine = $null
    $languages = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    foreach ($tag in 'ko', 'en') {
        foreach ($lang in $languages) {
            if ($lang.LanguageTag.Split('-')[0] -ceq $tag) {
                $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
                if ($engine) { break }
            }
        }
        if ($engine) { break }
    }
    if (!$engine) { exit 1 }

    $reader = [IO.BinaryReader]::new([Console]::OpenStandardInput())
    $nativeWidth = $reader.ReadUInt16()
    if ($nativeWidth -eq 320) { $height = 2 * 60 + 16 }
    elseif ($nativeWidth -eq 640) { $height = 2 * 120 + 16 }
    else { exit 1 }
    $width = 2 * $nativeWidth
    $size = $width * $height
    $writer = [IO.BinaryWriter]::new([Console]::OpenStandardOutput())
    for ($frame = 0; $frame -lt 2; $frame++) {
        $mask = 0
        $clock = 0
        $bytes = $reader.ReadBytes($size)
        if ($bytes.Length -ne $size) { exit 1 }
        $buffer = [System.Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions]::AsBuffer($bytes)
        $bitmap = [Windows.Graphics.Imaging.SoftwareBitmap]::CreateCopyFromBuffer(
            $buffer, [Windows.Graphics.Imaging.BitmapPixelFormat]::Gray8, $width, $height)
        try {
            $task = $asTask.Invoke($null, @($engine.RecognizeAsync($bitmap)))
            $task.Wait()
            foreach ($line in $task.Result.Lines) {
                foreach ($word in ($line.Text -csplit '\s+')) {
                    $index = [array]::IndexOf($labels, $word)
                    if ($index -ge 0) { $mask = $mask -bor (1 -shl $index) }
                    elseif ($word -cmatch '\A([01][0-9]|2[0-3]):([0-5][0-9]):([0-5][0-9])\z') {
                        $reading = 1 + 3600 * [int]$Matches[1] + 60 * [int]$Matches[2] + [int]$Matches[3]
                        if ($clock -eq 0) { $clock = $reading }
                        elseif ($clock -ne $reading) { $clock = -1 }
                    }
                }
            }
        } finally {
            $bitmap.Dispose()
        }
        $writer.Write([byte]$mask)
        $writer.Write([uint32][Math]::Max(0, $clock))
    }
    $writer.Flush()
} catch { exit 1 }
