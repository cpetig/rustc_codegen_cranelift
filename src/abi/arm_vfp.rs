//! Passing structures of floats on 32-bit Arm.
//!
//! The hard-float variant of the Arm procedure call standard passes a structure of up to four equal
//! floats or vectors in consecutive registers, or entirely on the stack. Cranelift doesn't know which
//! parameters belong together: it uses the first free register for each one. So where the result
//! would differ, the parameters are reordered here, and parameters without a meaning are added for
//! registers that have to stay unused.

use rustc_middle::ty::TyCtxt;
use rustc_target::callconv::{FnAbi, PassMode};
use rustc_target::spec::Arch;

use super::is_arm_base_aapcs;
use super::pass_mode::ArgAbiExt;
use crate::prelude::*;

/// A parameter of the Cranelift signature.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum ArmParam {
    /// The parameter with this index in the original order.
    Original(usize),
    /// An `f32` that takes up a register.
    Filler,
}

/// The registers `s0`-`s15`.
const REGS: usize = 16;

/// The number of single precision registers for a value of this type, which is also its alignment.
fn vfp_regs(ty: Type) -> Option<usize> {
    if ty == types::F16 || ty == types::F32 {
        Some(1)
    } else if ty == types::F64 {
        Some(2)
    } else if ty.is_vector() {
        Some(ty.bytes() as usize / 4)
    } else {
        None
    }
}

#[derive(Default)]
struct Allocator {
    used: [bool; REGS],
    /// Once something is on the stack, the registers that are still free stay unused.
    exhausted: bool,
}

impl Allocator {
    /// Allocate `count` consecutive values and return the first register.
    fn alloc(&mut self, regs: usize, align: usize, count: usize) -> Option<usize> {
        let len = regs * count;
        let start = (0..REGS)
            .step_by(align)
            .find(|&start| start + len <= REGS && !self.used[start..start + len].contains(&true))
            .filter(|_| !self.exhausted);
        match start {
            Some(start) => self.used[start..start + len].fill(true),
            None => self.exhausted = true,
        }
        start
    }
}

/// The order of the parameters in the Cranelift signature, if it isn't the original one.
pub(super) fn arm_param_order<'tcx>(
    tcx: TyCtxt<'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
) -> Option<Vec<ArmParam>> {
    if tcx.sess.target.arch != Arch::Arm
        || is_arm_base_aapcs(tcx, fn_abi)
        || crate::is_arm_soft_float(&tcx.sess.target)
    {
        return None;
    }

    // For each parameter the first register that it has to be passed in, if any.
    let mut positions = vec![None; fn_abi.ret.get_abi_return(tcx).0.iter().len()];
    let mut wanted = Allocator::default();
    let mut cranelift = Allocator::default();
    let mut differs = false;
    for arg in &fn_abi.args {
        let params = arg.get_abi_param(tcx);
        let Some(regs) = params.first().and_then(|param| vfp_regs(param.value_type)) else {
            // Integers. A structure with floats and other fields is passed as integers too.
            positions.extend(params.iter().map(|_| None));
            continue;
        };
        let group = if matches!(arg.mode, PassMode::Cast { .. }) { params.len() } else { 1 };
        for params in params.chunks(group) {
            let start = wanted.alloc(regs, regs, group);
            for i in 0..params.len() {
                let position = start.map(|start| start + i * regs);
                // Cranelift passes a vector as two `f64`s.
                for part in 0..regs.div_ceil(2) {
                    let actual = cranelift.alloc(regs.min(2), regs.min(2), 1);
                    differs |= actual != position.map(|position| position + 2 * part);
                }
                positions.push(position);
            }
        }
    }
    if !differs {
        return None;
    }

    // First the parameters in registers, from `s0` on without gaps, and then all others.
    let last = if wanted.exhausted { REGS } else { wanted.used.iter().rposition(|&u| u)? + 1 };
    let in_regs = (0..last).filter_map(|reg| {
        let param = positions.iter().position(|&position| position == Some(reg));
        param.map(ArmParam::Original).or((!wanted.used[reg]).then_some(ArmParam::Filler))
    });
    let others = positions.iter().enumerate().filter(|(_, position)| position.is_none());
    Some(in_regs.chain(others.map(|(i, _)| ArmParam::Original(i))).collect())
}
