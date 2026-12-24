//! Replaces `f64` instructions by calls into compiler-builtins for 32-bit Arm
//! targets whose FPU only has single precision (Cortex-M4F, M33).
//!
//! Cranelift still keeps `f64` values in registers there, and supports moving,
//! negating and selecting them, but nothing that needs arithmetic.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{Function, InstructionData, Opcode};

use crate::prelude::*;

pub(crate) fn needs_soft_f64(module: &dyn Module) -> bool {
    module.isa().isa_flags().iter().any(|flag| flag.name == "has_fp64" && flag.as_bool() == Some(false))
}

pub(crate) fn soft_f64(module: &mut dyn Module, func: &mut Function) {
    let mut pos = FuncCursor::new(func);
    while pos.next_block().is_some() {
        while let Some(inst) = pos.next_inst() {
            lower_inst(module, &mut pos, inst);
        }
    }
}

fn call(
    module: &mut dyn Module,
    pos: &mut FuncCursor<'_>,
    name: &str,
    ret: Type,
    args: &[Value],
) -> Value {
    let mut sig = module.make_signature();
    sig.params.extend(args.iter().map(|&arg| AbiParam::new(pos.func.dfg.value_type(arg))));
    sig.returns.push(AbiParam::new(ret));
    let func_id = module.declare_function(name, Linkage::Import, &sig).unwrap();
    let func_ref = module.declare_func_in_func(func_id, pos.func);
    let call = pos.ins().call(func_ref, args);
    pos.func.dfg.first_result(call)
}

fn lower_inst(module: &mut dyn Module, pos: &mut FuncCursor<'_>, inst: Inst) {
    use types::{F32, F64, I8, I32, I64};

    let opcode = pos.func.dfg.insts[inst].opcode();
    let args = pos.func.dfg.inst_args(inst).to_vec();
    let Some(&arg) = args.first() else { return };
    let Some(&result) = pos.func.dfg.inst_results(inst).first() else { return };
    let from = pos.func.dfg.value_type(arg);
    let to = pos.func.dfg.value_type(result);
    pos.set_srcloc(pos.func.srcloc(inst));

    let new = match (opcode, from, to) {
        (Opcode::Fadd, F64, _) => call(module, pos, "__adddf3", F64, &args),
        (Opcode::Fsub, F64, _) => call(module, pos, "__subdf3", F64, &args),
        (Opcode::Fmul, F64, _) => call(module, pos, "__muldf3", F64, &args),
        (Opcode::Fdiv, F64, _) => call(module, pos, "__divdf3", F64, &args),
        (Opcode::Sqrt, F64, _) => call(module, pos, "sqrt", F64, &args),
        (Opcode::Fpromote, F32, F64) => call(module, pos, "__extendsfdf2", F64, &args),
        (Opcode::Fdemote, F64, F32) => call(module, pos, "__truncdfsf2", F32, &args),
        (Opcode::Fcmp, F64, _) => {
            let InstructionData::FloatCompare { cond, .. } = pos.func.dfg.insts[inst] else {
                unreachable!()
            };
            // The result of a comparison with a NaN makes these conditions false (`!=`: true).
            let (name, int_cc) = match cond {
                FloatCC::Equal => ("__eqdf2", IntCC::Equal),
                FloatCC::NotEqual => ("__nedf2", IntCC::NotEqual),
                FloatCC::LessThan => ("__ltdf2", IntCC::SignedLessThan),
                FloatCC::LessThanOrEqual => ("__ledf2", IntCC::SignedLessThanOrEqual),
                FloatCC::GreaterThan => ("__gtdf2", IntCC::SignedGreaterThan),
                FloatCC::GreaterThanOrEqual => ("__gedf2", IntCC::SignedGreaterThanOrEqual),
                FloatCC::Unordered => ("__unorddf2", IntCC::NotEqual),
                FloatCC::Ordered => ("__unorddf2", IntCC::Equal),
                _ => unimplemented!("soft f64 comparison {cond}"),
            };
            let res = call(module, pos, name, I32, &args);
            let zero = pos.ins().iconst(I32, 0);
            pos.ins().icmp(int_cc, res, zero)
        }
        // The hardware does i32 <-> f32; i64 <-> f32 goes by way of f64.
        (Opcode::FcvtFromSint | Opcode::FcvtFromUint, _, _) if to == F64 || from == I64 => {
            let signed = opcode == Opcode::FcvtFromSint;
            let arg = match (from.bits() < 32, signed) {
                (true, true) => pos.ins().sextend(I32, arg),
                (true, false) => pos.ins().uextend(I32, arg),
                (false, _) => arg,
            };
            let name = match (from == I64, signed, to) {
                (false, true, F64) => "__floatsidf",
                (false, false, F64) => "__floatunsidf",
                (true, true, F64) => "__floatdidf",
                (true, false, F64) => "__floatundidf",
                (true, true, F32) => "__floatdisf",
                (true, false, F32) => "__floatundisf",
                _ => return,
            };
            call(module, pos, name, to, &[arg])
        }
        // These functions of compiler-builtins saturate and turn NaN into 0.
        (Opcode::FcvtToSintSat | Opcode::FcvtToUintSat, _, _) if from == F64 || to != I32 => {
            let signed = opcode == Opcode::FcvtToSintSat;
            let name = match (from, to == I64, signed) {
                (F64, false, true) => "__fixdfsi",
                (F64, false, false) => "__fixunsdfsi",
                (F64, true, true) => "__fixdfdi",
                (F64, true, false) => "__fixunsdfdi",
                (F32, true, true) => "__fixsfdi",
                (F32, true, false) => "__fixunssfdi",
                _ => return,
            };
            let wide = call(module, pos, name, if to == I64 { I64 } else { I32 }, &[arg]);
            if to.bits() >= 32 {
                wide
            } else {
                let clamped = if signed {
                    let min = pos.ins().iconst(I32, if to == I8 { i64::from(-128i32 as u32) } else { i64::from(-32768i32 as u32) });
                    let max = pos.ins().iconst(I32, if to == I8 { 127 } else { 32767 });
                    let val = pos.ins().smax(wide, min);
                    pos.ins().smin(val, max)
                } else {
                    let max = pos.ins().iconst(I32, if to == I8 { 255 } else { 65535 });
                    pos.ins().umin(wide, max)
                };
                pos.ins().ireduce(to, clamped)
            }
        }
        _ => return,
    };

    let func = &mut *pos.func;
    func.dfg.clear_results(inst);
    func.dfg.change_to_alias(result, new);
    pos.remove_inst_and_step_back();
}
