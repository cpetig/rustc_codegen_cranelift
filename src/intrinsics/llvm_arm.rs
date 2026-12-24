//! Emulate 32-bit Arm LLVM intrinsics

use rustc_ast::ast::{InlineAsmOptions, InlineAsmTemplatePiece};

use crate::inline_asm::codegen_inline_asm_inner;
use crate::intrinsics::*;
use crate::prelude::*;

pub(super) fn codegen_arm_llvm_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    intrinsic: &str,
    args: &[Spanned<mir::Operand<'tcx>>],
    target: Option<BasicBlock>,
) {
    // Instructions whose only operand is an immediate.
    let instruction = match intrinsic {
        "llvm.arm.hint" => Some("hint"),
        "llvm.arm.dmb" => Some("dmb"),
        "llvm.arm.dsb" => Some("dsb"),
        "llvm.arm.isb" => Some("isb"),
        _ => None,
    };
    let imm = args
        .first()
        .and_then(|arg| crate::constant::mir_operand_get_const_val(fx, &arg.node))
        .map(|imm| imm.to_u32());

    if let (Some(instruction), Some(imm)) = (instruction, imm) {
        codegen_inline_asm_inner(
            fx,
            &[InlineAsmTemplatePiece::String(format!("{instruction} #{imm}").into())],
            &[],
            InlineAsmOptions::NOSTACK,
        );
    } else {
        fx.tcx
            .dcx()
            .warn(format!("unsupported Arm llvm intrinsic {intrinsic}; replacing with trap"));
        let msg = format!("{intrinsic} is not yet supported.");
        crate::base::codegen_panic_nounwind(fx, &msg, fx.mir.span);
        return;
    }

    let dest = target.expect("all llvm intrinsics used by stdlib should return");
    let ret_block = fx.get_block(dest);
    fx.bcx.ins().jump(ret_block, &[]);
}
