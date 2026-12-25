$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force "$PSScriptRoot\build" | Out-Null
Add-Type -AssemblyName System.Drawing
# Icon.FromHandle().Save() reduces the artwork to a 16-color palette.
# Store each size as a full-color PNG inside the Windows icon instead.
$sizes=16,20,24,32,40,48,64,128,256
$images=[Collections.Generic.List[byte[]]]::new()
$brush=[Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#bdff32'))
try {
    foreach($size in $sizes){
        $bmp=[Drawing.Bitmap]::new($size,$size)
        $g=[Drawing.Graphics]::FromImage($bmp)
        $png=[IO.MemoryStream]::new()
        try {
            $g.SmoothingMode='AntiAlias'
            # Match web/favicon.svg on a 64-unit grid with transparent corners.
            $g.Clear([Drawing.Color]::Transparent)
            $g.ScaleTransform($size/64,$size/64)
            $tile=[Drawing.Drawing2D.GraphicsPath]::new()
            $background=[Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#090e0c'))
            try {
                $tile.AddArc(0,0,28,28,180,90)
                $tile.AddArc(36,0,28,28,270,90)
                $tile.AddArc(36,36,28,28,0,90)
                $tile.AddArc(0,36,28,28,90,90)
                $tile.CloseFigure()
                $g.FillPath($background,$tile)
            } finally { $tile.Dispose();$background.Dispose() }
            $g.TranslateTransform(6,13)
            foreach($poly in @('0,3 10,3 14,22 22,3 32,3 17,35 8,35','21,35 27,22 29,27 41,3 52,3 35,35','30,14 33,3 38,3 32,14')){
                $points=$poly.Split(' ') | ForEach-Object { $x,$y=$_.Split(',');[Drawing.Point]::new($x,$y) }
                $g.FillPolygon($brush,[Drawing.Point[]]$points)
            }
            $bmp.Save($png,[Drawing.Imaging.ImageFormat]::Png)
            $images.Add($png.ToArray())
        } finally { $png.Dispose();$g.Dispose();$bmp.Dispose() }
    }
} finally { $brush.Dispose() }
$writer=[IO.BinaryWriter]::new([IO.File]::Create("$PSScriptRoot\build\Wizza.ico"))
try {
    $writer.Write([uint16]0);$writer.Write([uint16]1);$writer.Write([uint16]$sizes.Count)
    $offset=6+16*$sizes.Count
    for($i=0;$i -lt $sizes.Count;$i++){
        $n=[byte]($sizes[$i]%256)
        $writer.Write($n);$writer.Write($n);$writer.Write([uint16]0)
        $writer.Write([uint16]1);$writer.Write([uint16]32)
        $writer.Write([int]$images[$i].Length);$writer.Write([int]$offset)
        $offset+=$images[$i].Length
    }
    foreach($data in $images){$writer.Write($data)}
} finally { $writer.Dispose() }
