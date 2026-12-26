//! segcam's pixels are vfx-core's CPU pixels (`vfx_core::cpu`): ARGB at 8, 16 or 32 bits,
//! laid out as After Effects lays them out. This adds the colour helpers the drawing uses.

pub use vfx_core::cpu::{Argb, Channel, Depth, View, ViewMut, convert};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

/// `p` with its colour weighted by alpha, for a straight pixel whose colour may be hidden.
pub fn weigh_color<C: Channel>(p: Argb<C>) -> Argb<C> {
    let alpha = p.alpha.to_unit();
    if alpha >= 1.0 {
        return p;
    }
    let weigh = |c: C| C::from_unit(c.to_unit() * alpha.max(0.0));
    Argb {
        alpha: p.alpha,
        red: weigh(p.red),
        green: weigh(p.green),
        blue: weigh(p.blue),
    }
}

/// A premultiplied pixel of `c` at `alpha`.
pub fn make_pixel<C: Channel>(c: Color, alpha: f32) -> Argb<C> {
    Argb {
        alpha: C::from_unit(alpha),
        red: C::from_unit(c.r * alpha),
        green: C::from_unit(c.g * alpha),
        blue: C::from_unit(c.b * alpha),
    }
}
