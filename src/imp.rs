use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;
use std::sync::Mutex;

use glib::Properties;
use glib::Quark;
use glib::object::ObjectExt;
use glib::subclass::prelude::*;
use gstreamer::MetaRef;
use gstreamer::subclass::prelude::*;
use gstreamer_analytics::AnalyticsRelationMeta;
use gstreamer_analytics::AnalyticsRelationMetaODExt as _;
use gstreamer_analytics::TensorDataType;
use gstreamer_analytics::TensorDimOrder;
use gstreamer_analytics::TensorMeta;
use gstreamer_base::subclass::BaseTransformMode;
use gstreamer_base::subclass::prelude::*;
use gstreamer_video::VideoInfo;
use once_cell::sync::Lazy;

use crate::decode;

#[derive(Debug)]
struct Settings {
    threshold: f32,
    iou: f32,
    label_file: Option<std::path::PathBuf>,
    labels: Vec<Quark>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threshold: 0.4,
            iou: 0.7,
            label_file: None,
            labels: vec![],
        }
    }
}

#[derive(Default, Properties)]
#[properties(wrapper_type = super::YoloRs)]
pub struct YoloRs {
    #[property(name = "class-confidence-threshold",
        get, set,
        type = f32,
        member = threshold,
        minimum = 0.0,
        maximum = 1.0,
        blurb = "Classes with a confidence level lower to this threshold will be excluded")]
    #[property(name = "iou-threshold",
        get, set,
        type = f32,
        member = iou,
        minimum = 0.0,
        maximum = 1.0,
        blurb = "Maximum intersection-over-union between bounding boxes to consider them distinct")]
    #[property(name = "label-file",
        get, set = Self::set_label_file,
        type = std::path::PathBuf,
        member = label_file,
        blurb = "Label file")]
    settings: Mutex<Settings>,
    info: Mutex<Option<VideoInfo>>,
}

impl YoloRs {
    fn set_label_file(&self, path: std::path::PathBuf) {
        let f = File::open(&path).expect("Failed to open file");
        let b = BufReader::new(f);

        let labels = b
            .lines()
            .map(|l| l.map(Quark::from_str))
            .collect::<Result<_, _>>()
            .expect("Failed to read line");

        let mut s = self.settings.lock().unwrap();
        s.label_file = Some(path);
        s.labels = labels;
    }
}

#[glib::object_subclass]
impl ObjectSubclass for YoloRs {
    const NAME: &'static str = "YoloRs";
    type Type = super::YoloRs;
    type ParentType = gstreamer_base::BaseTransform;
}

#[glib::derived_properties]
impl ObjectImpl for YoloRs {}

impl GstObjectImpl for YoloRs {}

impl ElementImpl for YoloRs {
    // Element metadata: visible in gst-inspect.
    fn metadata() -> Option<&'static gstreamer::subclass::ElementMetadata> {
        static METADATA: Lazy<gstreamer::subclass::ElementMetadata> = Lazy::new(|| {
            gstreamer::subclass::ElementMetadata::new(
                "GG template",
                "Filter/Effect",
                "A minimal template plugin written in Rust (ggtemplate)",
                "Your Name <you@example.com>",
            )
        });
        Some(&*METADATA)
    }

    // Pad templates: here we allow any caps for sink and src (very permissive).
    fn pad_templates() -> &'static [gstreamer::PadTemplate] {
        static TEMPLATES: Lazy<Vec<gstreamer::PadTemplate>> = Lazy::new(|| {
            let caps = gstreamer::Caps::new_empty_simple("video/x-raw");
            let sink = gstreamer::PadTemplate::new(
                "sink",
                gstreamer::PadDirection::Sink,
                gstreamer::PadPresence::Always,
                &caps,
            )
            .expect("Failed to create sink pad template");
            let src = gstreamer::PadTemplate::new(
                "src",
                gstreamer::PadDirection::Src,
                gstreamer::PadPresence::Always,
                &caps,
            )
            .expect("Failed to create src pad template");
            vec![sink, src]
        });
        &TEMPLATES
    }
}

impl BaseTransformImpl for YoloRs {
    const MODE: gstreamer_base::subclass::BaseTransformMode = BaseTransformMode::AlwaysInPlace;
    const PASSTHROUGH_ON_SAME_CAPS: bool = false;
    const TRANSFORM_IP_ON_PASSTHROUGH: bool = true;

    fn transform_ip(
        &self,
        buf: &mut gstreamer::BufferRef,
    ) -> Result<gstreamer::FlowSuccess, gstreamer::FlowError> {
        let tensor = buf.iter_meta().find_map(|m: MetaRef<TensorMeta>| {
            let tensor = m.typed_tensor(
                Quark::from_str("yolo-v11-out"),
                TensorDataType::Float32,
                TensorDimOrder::RowMajor,
                &[1, usize::MAX, usize::MAX],
            )?;

            if tensor.dims()[1] < 5 {
                None
            } else {
                Some(tensor.clone())
            }
        });

        if let Some(tensor) = tensor {
            let Some(ref info) = *self.info.lock().unwrap() else {
                return Err(gstreamer::FlowError::NotNegotiated);
            };

            let output = tensor.data().map_readable().unwrap();
            let output = safe_transmute::transmute_many_pedantic::<f32>(output.as_slice()).unwrap();
            let preds =
                ndarray::ArrayView::from_shape((tensor.dims()[1], tensor.dims()[2]), output)
                    .unwrap();

            let settings = self.settings.lock().unwrap();
            let boxes = decode::output_to_boxes(
                &preds,
                info.width() as usize,
                info.height() as usize,
                settings.threshold,
            );
            let filtered = decode::non_max_surpression(&boxes, (settings.iou * 100.0) as u32);

            let mut rmeta = AnalyticsRelationMeta::add(buf);

            for b in filtered {
                let _ = rmeta.add_od_mtd(
                    settings
                        .labels
                        .get(b.cls)
                        .copied()
                        .unwrap_or_else(|| Quark::from_str("Yolo-None")),
                    b.top_left.0 as i32,
                    b.top_left.1 as i32,
                    (b.bottom_right.0 - b.top_left.0) as i32,
                    (b.bottom_right.1 - b.top_left.1) as i32,
                    b.confidence,
                );
            }
        }

        Ok(gstreamer::FlowSuccess::Ok)
    }

    fn set_caps(
        &self,
        incaps: &gstreamer::Caps,
        outcaps: &gstreamer::Caps,
    ) -> Result<(), gstreamer::LoggableError> {
        let info = VideoInfo::from_caps(incaps)?;
        *self.info.lock().unwrap() = Some(info);
        self.parent_set_caps(incaps, outcaps)
    }

    // TODO use this instead of a transform ??
    fn transform_meta<'a>(
        &self,
        outbuf: &mut gstreamer::BufferRef,
        meta: gstreamer::MetaRef<'a, gstreamer::Meta>,
        inbuf: &'a gstreamer::BufferRef,
    ) -> bool {
        self.parent_transform_meta(outbuf, meta, inbuf)
    }
}
