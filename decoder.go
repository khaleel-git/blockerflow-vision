package main

import "fmt"

const boxValues = 4

// MaxPerClass reads a YOLOv8 export's raw output, [1, 4+classes, anchors] (or the transposed
// [1, anchors, 4+classes]): for every anchor a box and one score per class. It returns the best score
// each class reached at any anchor; the boxes and non-maximum suppression are not needed for that.
func MaxPerClass(output []float32, dims []int64, classCount int) ([]float32, error) {
	if len(dims) != 3 || dims[0] != 1 {
		return nil, fmt.Errorf("unexpected output shape %v", dims)
	}
	a, b := int(dims[1]), int(dims[2])
	fields := boxValues + classCount
	if len(output) < a*b {
		return nil, fmt.Errorf("output has %d values, shape %v needs %d", len(output), dims, a*b)
	}
	best := make([]float32, classCount)
	switch fields {
	case a: // [1, fields, anchors]
		for c := 0; c < classCount; c++ {
			row := (boxValues + c) * b
			var max float32
			for i := 0; i < b; i++ {
				if v := output[row+i]; v > max {
					max = v
				}
			}
			best[c] = max
		}
	case b: // [1, anchors, fields]
		for i := 0; i < a; i++ {
			row := i*b + boxValues
			for c := 0; c < classCount; c++ {
				if v := output[row+c]; v > best[c] {
					best[c] = v
				}
			}
		}
	default:
		return nil, fmt.Errorf("output shape %v has no axis of %d", dims, fields)
	}
	return best, nil
}

// MaxPerClassWithBoxes is MaxPerClass plus, for every class, the box (centre x, centre y, width, height,
// in model pixels) of the anchor where that class scored best: where in the picture the model saw it.
// Blockerflow's context rules need it (a "female breast" box on a bare male chest, a covered box at the
// same place as an exposed one). boxes has 4 values a class, in Labels order.
func MaxPerClassWithBoxes(output []float32, dims []int64, classCount int) (best, boxes []float32, err error) {
	if len(dims) != 3 || dims[0] != 1 {
		return nil, nil, fmt.Errorf("unexpected output shape %v", dims)
	}
	a, b := int(dims[1]), int(dims[2])
	fields := boxValues + classCount
	if len(output) < a*b {
		return nil, nil, fmt.Errorf("output has %d values, shape %v needs %d", len(output), dims, a*b)
	}
	best = make([]float32, classCount)
	boxes = make([]float32, boxValues*classCount)
	anchor := make([]int, classCount)
	for c := range best {
		best[c] = -1
	}
	switch fields {
	case a: // [1, fields, anchors]
		for c := 0; c < classCount; c++ {
			row := (boxValues + c) * b
			for i := 0; i < b; i++ {
				if v := output[row+i]; v > best[c] {
					best[c], anchor[c] = v, i
				}
			}
			for k := 0; k < boxValues; k++ {
				boxes[c*boxValues+k] = output[k*b+anchor[c]]
			}
		}
	case b: // [1, anchors, fields]
		for i := 0; i < a; i++ {
			row := i*b + boxValues
			for c := 0; c < classCount; c++ {
				if v := output[row+c]; v > best[c] {
					best[c], anchor[c] = v, i
				}
			}
		}
		for c := 0; c < classCount; c++ {
			copy(boxes[c*boxValues:(c+1)*boxValues], output[anchor[c]*b:anchor[c]*b+boxValues])
		}
	default:
		return nil, nil, fmt.Errorf("output shape %v has no axis of %d", dims, fields)
	}
	for c := range best {
		if best[c] < 0 {
			best[c] = 0
		}
	}
	return best, boxes, nil
}
