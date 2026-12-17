package main

// The second model, Wingman Jr. N017 (MobileNetV4, 8-bit, Apache-2.0, github.com/wingman-jr-addon/model):
// one 224 x 224 picture in; safe, questionable, racy and explicit probabilities out (its second output).
// Blockerflow asks it only about a look NudeNet is half sure of, so that two models must agree before such
// a look counts (Blockerflow for Android 1.0.38, vision/SecondOpinion.kt).
// The model file itself is embedded where it is run (model_windows.go).

const (
	SecondSide    = 224
	SecondClasses = 4
	// secondOutput is the output holding the probabilities (Android: r[1]).
	secondOutput = 1
)

var (
	imageNetMean = [3]float32{0.485, 0.456, 0.406}
	imageNetStd  = [3]float32{0.229, 0.224, 0.225}
)

// toSecondInput scales the Side x Side RGB request to SecondSide x SecondSide (bilinear) as three
// ImageNet-normalised planes: Android's SecondOpinion.fill, line by line.
func toSecondInput(rgb []byte, dst []float32) {
	const from = Side
	plane := SecondSide * SecondSide
	scale := float32(from) / SecondSide
	clamp := func(v, hi float32) float32 {
		if v < 0 {
			return 0
		}
		if v > hi {
			return hi
		}
		return v
	}
	for y := 0; y < SecondSide; y++ {
		sy := clamp((float32(y)+0.5)*scale-0.5, from-1)
		y0 := int(sy)
		y1 := min(y0+1, from-1)
		fy := sy - float32(y0)
		for x := 0; x < SecondSide; x++ {
			sx := clamp((float32(x)+0.5)*scale-0.5, from-1)
			x0 := int(sx)
			x1 := min(x0+1, from-1)
			fx := sx - float32(x0)
			for ch := 0; ch < 3; ch++ {
				v := func(px, py int) float32 { return float32(rgb[(py*from+px)*3+ch]) }
				top := v(x0, y0) + (v(x1, y0)-v(x0, y0))*fx
				bottom := v(x0, y1) + (v(x1, y1)-v(x0, y1))*fx
				dst[ch*plane+y*SecondSide+x] = ((top+(bottom-top)*fy)/255 - imageNetMean[ch]) / imageNetStd[ch]
			}
		}
	}
}
