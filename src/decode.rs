use ndarray::ArrayView;

#[derive(Debug, Clone)]
pub struct BoundingBox {
    pub top_left: (u32, u32),
    pub bottom_right: (u32, u32),
    pub confidence: f32,
    pub cls: usize,
}

impl BoundingBox {
    pub fn new(
        top_left: (u32, u32),
        bottom_right: (u32, u32),
        confidence: f32,
        cls: usize,
    ) -> Self {
        Self {
            top_left,
            bottom_right,
            confidence,
            cls,
        }
    }

    pub fn area(&self) -> u32 {
        (self.bottom_right.0 - self.top_left.0) * (self.bottom_right.1 - self.top_left.1)
    }

    pub fn intersection_over_union(&self, other: &Self) -> u32 {
        let tl = (
            self.top_left.0.max(other.top_left.0),
            self.top_left.1.max(other.top_left.1),
        );
        let br = (
            self.bottom_right.0.min(other.bottom_right.0),
            self.bottom_right.1.min(other.bottom_right.1),
        );

        let area = (br.0.saturating_sub(tl.0)) * (br.1.saturating_sub(tl.1));
        area * 100 / (self.area() + other.area() - area)
    }
}

pub fn output_to_boxes(
    output: &ArrayView<f32, ndarray::Dim<[usize; 2]>>,
    width: usize,
    height: usize,
    confidence_threshold: f32,
) -> Vec<BoundingBox> {
    let mut boxes: Vec<BoundingBox> = output
        .axis_iter(ndarray::Axis(1))
        .filter_map(|o| {
            // Array is top x, top y, bottom x, bottom y, confidence per class*
            //let (class, confidence) = o[4..].iter().enumerate();

            let classification = o.slice(ndarray::s!(4..));
            let (cls, &confidence) = classification
                .iter()
                .enumerate()
                .reduce(|a, b| if a.1 > b.1 { a } else { b })?;
            //println!("confidence: {} - arr: {}", confidence, o);

            if confidence < confidence_threshold {
                return None;
            }

            let top_left = (
                (((o[0] - o[2] / 2.0) * (width as f32)) as u32).min(width as u32 - 1),
                (((o[1] - o[3] / 2.0) * (height as f32)) as u32).min(height as u32 - 1),
            );

            let bottom_right = (
                (((o[0] + o[2] / 2.0) * (width as f32)) as u32).min(width as u32 - 1),
                (((o[1] + o[3] / 2.0) * (height as f32)) as u32).min(height as u32 - 1),
            );
            let bbox = BoundingBox::new(top_left, bottom_right, confidence, cls);
            //println!("-> {:?}", bbox);

            Some(bbox)
        })
        .collect();

    boxes.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap());
    boxes
}

pub fn non_max_surpression(boxes: &[BoundingBox], threshold: u32) -> Vec<BoundingBox> {
    let mut filtered: Vec<BoundingBox> = Vec::with_capacity(boxes.len());
    for b in boxes {
        if filtered
            .iter()
            .all(|o| o.intersection_over_union(b) < threshold)
        {
            filtered.push(b.clone())
        }
    }

    filtered
}
