Add-Type -AssemblyName System.Speech
$demoRoot = $PSScriptRoot
$demoScenes = Get-Content -LiteralPath (Join-Path $demoRoot 'scenes.json') -Raw | ConvertFrom-Json
$demoVoice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$demoVoice.SelectVoice('Microsoft Zira Desktop')
$demoVoice.Rate = 1
for ($i = 0; $i -lt $demoScenes.Count; $i++) {
    for ($j = 0; $j -lt $demoScenes[$i].lines.Count; $j++) {
        $demoVoice.SetOutputToWaveFile((Join-Path $demoRoot "voice-$i-$j.wav"))
        $demoVoice.Speak($demoScenes[$i].lines[$j])
        $demoVoice.SetOutputToNull()
    }
}
$demoVoice.Dispose()
