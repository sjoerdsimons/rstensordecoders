use glib::prelude::*;

mod decode;
mod imp;

glib::wrapper! {
    pub struct YoloRs(ObjectSubclass<imp::YoloRs>) @extends gstreamer_base::BaseTransform, gstreamer::Element, gstreamer::Object;
}

impl YoloRs {
    pub fn register(plugin: &gstreamer::Plugin) -> Result<(), glib::BoolError> {
        // name: element name in pipelines
        gstreamer::Element::register(
            Some(plugin),
            "yolov11tensordecrs",
            gstreamer::Rank::NONE,
            Self::static_type(),
        )
    }
}

gstreamer::plugin_define!(
    rstensordecoders,
    env!("CARGO_PKG_DESCRIPTION"),
    plugin_init,
    env!("CARGO_PKG_VERSION"),
    "MIT or Apache",
    env!("CARGO_PKG_NAME"),
    env!("CARGO_PKG_NAME"),
    env!("CARGO_PKG_REPOSITORY"),
    env!("BUILD_REL_DATE")
);

fn plugin_init(plugin: &gstreamer::Plugin) -> Result<(), glib::BoolError> {
    // register our element(s)
    YoloRs::register(plugin)?;
    Ok(())
}
