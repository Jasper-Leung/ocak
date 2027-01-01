//! Prefill matmuls on the matrix units of RDNA4 and NVIDIA (`VK_KHR_cooperative_matrix`, `qmm_q8_cm.comp`): opt-in by
//! `OCAK_QMM_COOPMAT`. Without it, or on any other GPU, no extension, feature or pipeline is added and every kernel stays as
//! it is.
use ash::{vk, Entry, Instance};
use std::ffi::CStr;

/// Matrix size (M = N), subgroup size and workgroup size of `qmm_q8_cm.comp`.
const MD: u32 = 16;
/// The K it has builds for. 32 is a whole block of weights; RDNA4 was measured with 16 and keeps it.
const KD: [u32; 2] = [32, 16];
pub(crate) const SGS: u32 = 32;
const LOCAL_SIZE: u32 = 256;

/// (pipeline name, SPIR-V) per weight format, in `qmmq_index` order.
type Set = [(&'static str, &'static [u8]); 22];

macro_rules! set {
    ($pre:literal) => {
        set!($pre, "_q4_k" "_q5_k" "_q6_k" "_q8_0" "_q2_k" "_q3_k" "_iq4_nl" "_iq4_xs" "_iq3_s" "_iq3_xxs" "_iq2_xs"
            "_iq2_s" "_iq2_xxs" "_iq1_s" "_iq1_m" "_nvfp4" "_ptq1_0" "_q5_0" "_q4_0" "_q5_1" "_mxfp4" "_q2_0")
    };
    ($pre:literal, $($f:literal)*) => {
        &[$((concat!($pre, $f), include_bytes!(concat!(env!("OUT_DIR"), "/", $pre, $f, ".spv")) as &[u8])),*]
    };
}

/// The dense matmuls, 256 columns per workgroup (`QMMQ_BN`), for matrices of this K.
pub(crate) fn dense(k: u32) -> &'static Set {
    if k == 32 {
        set!("qmmqcm32")
    } else {
        set!("qmmqcm")
    }
}

/// The MoE ones, 64 columns per workgroup (`QMMQG_BN`).
pub(crate) fn grouped(k: u32) -> &'static Set {
    if k == 32 {
        set!("qmmqgcm32")
    } else {
        set!("qmmqgcm")
    }
}

/// RDNA4 by the chip name RADV appends to the device name. The extension alone says nothing about speed: RADV has it from
/// RDNA3 on, AMD's own driver on GPUs without matrix units too. `VK_EXT_shader_float8` is no test either (GFX11.7 has it).
fn is_rdna4(radv: bool, device_name: &str) -> bool {
    radv && device_name.contains("(RADV GFX120")
}

/// GPUs whose matrix units may be used when asked for.
fn has_units(radv: bool, device_name: &str) -> bool {
    is_rdna4(radv, device_name) || device_name.contains("NVIDIA")
}

/// The K of the matrices this device runs them with; `None` leaves everything as it is. `OCAK_QMM_COOPMAT=any` tries any
/// GPU whose driver has fitting matrices, for tests.
pub(crate) unsafe fn pick(
    entry: &Entry,
    instance: &Instance,
    phys: vk::PhysicalDevice,
    exts: &[vk::ExtensionProperties],
    radv: bool,
    device_name: &str,
) -> Option<u32> {
    let any = match std::env::var("OCAK_QMM_COOPMAT").as_deref() {
        Ok("1") => false,
        Ok("any") => true,
        _ => return None,
    };
    let checked = if any || has_units(radv, device_name) {
        check(entry, instance, phys, exts, radv)
    } else {
        Err(format!("{device_name} is neither an RDNA4 GPU with Mesa RADV nor an NVIDIA GPU"))
    };
    match &checked {
        Ok(k) => eprintln!("ocak: prefill matmuls on the matrix units ({MD}x{MD}x{k})"),
        Err(e) => eprintln!("ocak: OCAK_QMM_COOPMAT ignored: {e}"),
    }
    checked.ok()
}

/// The driver's matrices, such as `16x16x32 s8*s8+s32`.
fn describe(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> String {
    let ty = |t: vk::ComponentTypeKHR| match t {
        vk::ComponentTypeKHR::FLOAT16 => "f16".to_string(),
        vk::ComponentTypeKHR::FLOAT32 => "f32".to_string(),
        vk::ComponentTypeKHR::SINT8 => "s8".to_string(),
        vk::ComponentTypeKHR::UINT8 => "u8".to_string(),
        vk::ComponentTypeKHR::SINT32 => "s32".to_string(),
        vk::ComponentTypeKHR::UINT32 => "u32".to_string(),
        t => format!("type{}", t.as_raw()),
    };
    let one = |p: &vk::CooperativeMatrixPropertiesKHR<'_>| {
        let sat = if p.saturating_accumulation != 0 { " sat" } else { "" };
        let scope = if p.scope == vk::ScopeKHR::SUBGROUP {
            ""
        } else {
            " (not per subgroup)"
        };
        format!(
            "{}x{}x{} {}*{}+{}{sat}{scope}",
            p.m_size,
            p.n_size,
            p.k_size,
            ty(p.a_type),
            ty(p.b_type),
            ty(p.c_type)
        )
    };
    props.iter().map(one).collect::<Vec<_>>().join(", ")
}

/// The K to use, if the driver has the int8 matrices and the FP32 ones that the results are added up in.
fn fitting(props: &[vk::CooperativeMatrixPropertiesKHR<'_>], radv: bool) -> Option<u32> {
    let (a, r) = (vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32);
    let mut sizes = KD;
    if radv {
        sizes.reverse();
    }
    sizes.into_iter().find(|&k| {
        props.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (MD, MD, k)
                && (p.a_type, p.b_type, p.c_type, p.result_type) == (a, a, r, r)
                && p.saturating_accumulation == 0
                && p.scope == vk::ScopeKHR::SUBGROUP
        })
    })
}

/// Everything `qmm_q8_cm.comp` needs from the driver.
unsafe fn check(
    entry: &Entry,
    instance: &Instance,
    phys: vk::PhysicalDevice,
    exts: &[vk::ExtensionProperties],
    radv: bool,
) -> Result<u32, String> {
    if !exts
        .iter()
        .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::cooperative_matrix::NAME)
    {
        return Err("no VK_KHR_cooperative_matrix".into());
    }
    let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut cm)
        .push_next(&mut f12)
        .push_next(&mut f13);
    instance.get_physical_device_features2(phys, &mut f2);
    let needed = [
        cm.cooperative_matrix,
        f12.vulkan_memory_model,
        f12.vulkan_memory_model_device_scope,
        f13.subgroup_size_control,
        f13.compute_full_subgroups,
    ];
    if needed.contains(&0) {
        return Err("a required device feature is missing".into());
    }
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut pcm = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13).push_next(&mut pcm);
    instance.get_physical_device_properties2(phys, &mut p2);
    if !(p13.min_subgroup_size..=p13.max_subgroup_size).contains(&SGS)
        || !p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
        || p13.max_compute_workgroup_subgroups < LOCAL_SIZE / SGS
    {
        return Err(format!("compute pipelines cannot be pinned to {SGS} lanes"));
    }
    if !pcm.cooperative_matrix_supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        return Err("no matrices in compute shaders".into());
    }
    let cm_fn = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let props = cm_fn
        .get_physical_device_cooperative_matrix_properties(phys)
        .map_err(|e| e.to_string())?;
    fitting(&props, radv).ok_or_else(|| format!("no {MD}x{MD}x{MD} or {MD}x{MD}x32 int8 matrices, only: {}", describe(&props)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RDNA3 has the extension too, but its kernels were tuned without it: only RDNA4 may take this path.
    #[test]
    fn only_rdna4_with_radv() {
        assert!(is_rdna4(true, "AMD Radeon RX 9060 XT (RADV GFX1200)"));
        assert!(is_rdna4(true, "AMD Radeon RX 9070 XT (RADV GFX1201)"));
        for n in [
            "AMD Radeon RX 6700 XT (RADV NAVI22)",
            "AMD Radeon RX 7600 (RADV NAVI33)",
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            "AMD Radeon Graphics (RADV PHOENIX)",
            "AMD Radeon 890M (RADV STRIX1)",
            "AMD Radeon Graphics (RADV GFX1102)",
            "AMD Radeon Graphics (RADV GFX1170)",
        ] {
            assert!(!is_rdna4(true, n), "{n}");
        }
        assert!(!is_rdna4(false, "AMD Radeon RX 9070 XT"));
        assert!(has_units(false, "NVIDIA GeForce RTX 5060"));
        assert!(!has_units(false, "Intel(R) Arc(tm) B580 Graphics (BMG G21)"));
        assert!(!has_units(true, "AMD Radeon RX 7600 (RADV NAVI33)"));
    }

    #[test]
    fn a_whole_block_is_preferred() {
        let (i8s, i32s, half) = (
            vk::ComponentTypeKHR::SINT8,
            vk::ComponentTypeKHR::SINT32,
            vk::ComponentTypeKHR::FLOAT16,
        );
        let p = |k, a, c, scope| vk::CooperativeMatrixPropertiesKHR {
            m_size: 16,
            n_size: 16,
            k_size: k,
            a_type: a,
            b_type: a,
            c_type: c,
            result_type: c,
            scope,
            ..Default::default()
        };
        let sub = vk::ScopeKHR::SUBGROUP;
        assert_eq!(fitting(&[p(16, i8s, i32s, sub), p(32, i8s, i32s, sub)], false), Some(32));
        assert_eq!(fitting(&[p(32, i8s, i32s, sub), p(16, i8s, i32s, sub)], true), Some(16));
        assert_eq!(fitting(&[p(16, half, half, sub), p(16, i8s, i32s, sub)], false), Some(16));
        assert_eq!(
            fitting(&[p(16, half, half, sub), p(32, i8s, i32s, vk::ScopeKHR::WORKGROUP)], false),
            None
        );
        assert_eq!(
            describe(&[p(16, half, half, sub), p(32, i8s, i32s, sub)]),
            "16x16x16 f16*f16+f16, 16x16x32 s8*s8+s32"
        );
    }

    /// The sets are indexed by `qmmq_index`: a format out of place would run another format's kernel.
    #[test]
    fn sets_follow_the_format_order() {
        use crate::WType::*;
        for ty in [
            Q4K, Q5K, Q6K, Q8_0, Q2K, Q3K, IQ4NL, IQ4XS, IQ3S, IQ3XXS, IQ2XS, IQ2S, IQ2XXS, IQ1S, IQ1M, NVFP4, PTQ1_0, Q5_0, Q4_0, Q5_1,
            MXFP4, Q2_0,
        ] {
            for (set, build) in [
                (dense(16), "qmmqcm_"),
                (grouped(16), "qmmqgcm_"),
                (dense(32), "qmmqcm32_"),
                (grouped(32), "qmmqgcm32_"),
            ] {
                let format = set[crate::qmmq_index(ty).unwrap()].0.strip_prefix(build).unwrap();
                assert_eq!(format.replace('_', ""), format!("{ty:?}").to_lowercase().replace('_', ""));
            }
        }
    }
}
