//! Emulate 32-bit Arm LLVM intrinsics

use rustc_abi::FieldIdx;
use rustc_ast::ast::{InlineAsmOptions, InlineAsmTemplatePiece};
use rustc_target::asm::*;

use crate::inline_asm::{
    ARM_FEATURE_DIRECTIVES, CInlineAsmOperand, asm_operand_value, codegen_inline_asm_inner,
};
use crate::intrinsics::*;
use crate::prelude::*;

pub(super) fn codegen_arm_llvm_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    intrinsic: &str,
    args: &[Spanned<mir::Operand<'tcx>>],
    ret: CPlace<'tcx>,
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
    } else if intrinsic.starts_with("llvm.arm.neon.")
        && codegen_neon_intrinsic(fx, intrinsic, args, ret)
        || codegen_scalar_intrinsic(fx, intrinsic, args, ret)
    {
        // Already done.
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

/// Intrinsics for a single instruction with general purpose registers as operands.
///
/// Returns false if the intrinsic isn't supported.
fn codegen_scalar_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    intrinsic: &str,
    args: &[Spanned<mir::Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    let instruction = intrinsic.strip_prefix("llvm.arm.").unwrap();
    let operands = match instruction {
        // `sel` uses the flags of an earlier intrinsic like `sadd8`. Nothing in between changes
        // them unless the program itself does calculations with vectors there.
        "qadd" | "qadd16" | "qadd8" | "qasx" | "qsax" | "qsub" | "qsub16" | "qsub8" | "sadd16"
        | "sadd8" | "sasx" | "sel" | "shadd16" | "shadd8" | "shsub16" | "shsub8" | "smuad"
        | "smuadx" | "smulbb" | "smulbt" | "smultb" | "smultt" | "smulwb" | "smulwt" | "smusd"
        | "smusdx" | "ssub8" | "usad8" | "usub8" => "r0, r1".to_owned(),
        "smlabb" | "smlabt" | "smlad" | "smlatb" | "smlatt" | "smlawb" | "smlawt" | "smlsd" => {
            "r0, r1, r2".to_owned()
        }
        "crc32b" | "crc32h" | "crc32w" | "crc32cb" | "crc32ch" | "crc32cw" => {
            fx.inline_asm.push_str(ARM_FEATURE_DIRECTIVES);
            "r0, r1".to_owned()
        }
        "ssat" | "usat" => {
            let Some(bits) = crate::constant::mir_operand_get_const_val(fx, &args[1].node) else {
                return false;
            };
            format!("#{}, r0", bits.to_u32())
        }
        _ => return false,
    };

    let reg = |reg| InlineAsmRegOrRegClass::Reg(InlineAsmReg::Arm(reg));
    let mut asm_operands = vec![CInlineAsmOperand::Out {
        reg: reg(ArmInlineAsmReg::r0),
        late: true,
        place: Some(ret),
    }];
    for (arg, arg_reg) in
        args.iter().zip([ArmInlineAsmReg::r0, ArmInlineAsmReg::r1, ArmInlineAsmReg::r2])
    {
        let value = codegen_operand(fx, &arg.node).load_scalar(fx);
        asm_operands.push(CInlineAsmOperand::In { reg: reg(arg_reg), value });
    }
    codegen_inline_asm_inner(
        fx,
        &[InlineAsmTemplatePiece::String(format!("{instruction} r0, {operands}").into())],
        &asm_operands,
        InlineAsmOptions::NOSTACK,
    );
    true
}

/// Registers of the vector operands of a Neon instruction, as numbers of D registers. Q registers
/// are pairs of D registers.
#[derive(Copy, Clone)]
struct NeonReg {
    d: usize,
    is_q: bool,
}

impl NeonReg {
    fn name(self) -> String {
        if self.is_q { format!("q{}", self.d / 2) } else { format!("d{}", self.d) }
    }

    fn asm_reg(self) -> InlineAsmRegOrRegClass {
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::Arm(
            ArmInlineAsmReg::parse(&self.name()).unwrap(),
        ))
    }
}

/// Allocates consecutive registers, as lists of registers (`vtbl`, `vld3`, ...) need them.
struct NeonRegAllocator {
    next: usize,
}

impl NeonRegAllocator {
    fn alloc(&mut self, size: Size) -> NeonReg {
        let is_q = match size.bytes() {
            // Scalar operands of the SHA-1 instructions are the lowest lane of a Q register.
            4 | 16 => true,
            8 => false,
            _ => unreachable!("Neon operand of {size:?}"),
        };
        if is_q {
            self.next = self.next.next_multiple_of(2);
        }
        let reg = NeonReg { d: self.next, is_q };
        self.next += if is_q { 2 } else { 1 };
        reg
    }
}

/// The size and kind of the lanes of a vector type.
fn neon_lane<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> (u64, bool) {
    let lane_ty = if ty.is_simd() { ty.simd_size_and_type(fx.tcx).1 } else { ty };
    (fx.layout_of(lane_ty).size.bits(), lane_ty.is_floating_point())
}

/// The vectors of a type like `uint8x16_t` or `uint8x16x3_t`.
fn neon_vector_places<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    place: CPlace<'tcx>,
) -> Vec<CPlace<'tcx>> {
    if place.layout().ty.is_simd() || place.layout().ty.is_integral() {
        vec![place]
    } else {
        (0..place.layout().fields.count())
            .map(|i| place.place_field(fx, FieldIdx::from_usize(i)))
            .collect()
    }
}

/// Returns the instructions for an intrinsic without memory access and whether they overwrite the
/// first operand with the result.
///
/// `lane` is the size of the lanes of the first operand.
fn neon_instructions(
    op: &str,
    dst: NeonReg,
    args: &[NeonReg],
    (lane, is_float): (u64, bool),
    imm: Option<u32>,
) -> Option<(String, bool)> {
    let names = args.iter().map(|reg| reg.name()).collect::<Vec<_>>();
    let all = names.join(", ");
    let dst = dst.name();
    let list = |regs: &[NeonReg]| {
        format!("{{{}}}", regs.iter().map(|reg| reg.name()).collect::<Vec<_>>().join(", "))
    };

    // Instructions that work on the lanes of all operands in the same way.
    let int = |mnemonic, kind| {
        let kind = if is_float { "f" } else { kind };
        Some(format!("{mnemonic}.{kind}{lane} {dst}, {all}"))
    };
    let simple = match op {
        "vabds" => int("vabd", "s"),
        "vabdu" => int("vabd", "u"),
        "vacge" => int("vacge", "f"),
        "vacgt" => int("vacgt", "f"),
        "vcls" => int("vcls", "s"),
        "vhadds" => int("vhadd", "s"),
        "vhaddu" => int("vhadd", "u"),
        "vhsubs" => int("vhsub", "s"),
        "vhsubu" => int("vhsub", "u"),
        "vmaxnm" => int("vmaxnm", "f"),
        "vmaxs" => int("vmax", "s"),
        "vminnm" => int("vminnm", "f"),
        "vmins" => int("vmin", "s"),
        "vmullp" => int("vmull", "p"),
        "vmulp" => int("vmul", "p"),
        "vpadd" => int("vpadd", "i"),
        "vpaddls" => int("vpaddl", "s"),
        "vpaddlu" => int("vpaddl", "u"),
        "vpmaxs" => int("vpmax", "s"),
        "vpmaxu" => int("vpmax", "u"),
        "vpmins" => int("vpmin", "s"),
        "vpminu" => int("vpmin", "u"),
        "vqabs" => int("vqabs", "s"),
        "vqdmulh" => int("vqdmulh", "s"),
        "vqdmull" => int("vqdmull", "s"),
        "vqmovns" => int("vqmovn", "s"),
        "vqmovnsu" => int("vqmovun", "s"),
        "vqmovnu" => int("vqmovn", "u"),
        "vqneg" => int("vqneg", "s"),
        "vqrdmulh" => int("vqrdmulh", "s"),
        "vqrshifts" => int("vqrshl", "s"),
        "vqrshiftu" => int("vqrshl", "u"),
        "vqshifts" => int("vqshl", "s"),
        "vqshiftu" => int("vqshl", "u"),
        "vraddhn" => int("vraddhn", "i"),
        "vrecpe" => int("vrecpe", "u"),
        "vrecps" => int("vrecps", "f"),
        "vrhadds" => int("vrhadd", "s"),
        "vrhaddu" => int("vrhadd", "u"),
        "vrshifts" => int("vrshl", "s"),
        "vrshiftu" => int("vrshl", "u"),
        "vrsqrte" => int("vrsqrte", "u"),
        "vrsqrts" => int("vrsqrts", "f"),
        "vrsubhn" => int("vrsubhn", "i"),
        "vshifts" => int("vshl", "s"),
        "vshiftu" => int("vshl", "u"),
        _ => None,
    };
    if let Some(simple) = simple {
        return Some((simple, false));
    }

    // Instructions that also read the register they write to.
    let mnemonic = match op {
        "aesd" => Some("aesd.8"),
        "aese" => Some("aese.8"),
        "sdot" => Some("vsdot.s8"),
        "sha1c" => Some("sha1c.32"),
        "sha1m" => Some("sha1m.32"),
        "sha1p" => Some("sha1p.32"),
        "sha1su0" => Some("sha1su0.32"),
        "sha1su1" => Some("sha1su1.32"),
        "sha256h" => Some("sha256h.32"),
        "sha256h2" => Some("sha256h2.32"),
        "sha256su0" => Some("sha256su0.32"),
        "sha256su1" => Some("sha256su1.32"),
        "smmla" => Some("vsmmla.s8"),
        "udot" => Some("vudot.u8"),
        "ummla" => Some("vummla.u8"),
        "usdot" => Some("vusdot.s8"),
        "usmmla" => Some("vusmmla.s8"),
        "vbsl" => Some("vbsl"),
        _ => None,
    };
    if let Some(mnemonic) = mnemonic {
        return Some((format!("{mnemonic} {all}"), true));
    }

    let v = |i: usize| &names[i];
    Some(match op {
        "aesimc" => (format!("aesimc.8 {dst}, {all}"), false),
        "aesmc" => (format!("aesmc.8 {dst}, {all}"), false),
        "sha1h" => (format!("sha1h.32 {dst}, {all}"), false),

        // The lanes of the operand to add are half as large as those of the first one.
        "vpadals" => (format!("vpadal.s{} {all}", lane / 2), true),
        "vpadalu" => (format!("vpadal.u{} {all}", lane / 2), true),

        "vtbl1" | "vtbl2" | "vtbl3" | "vtbl4" => {
            let (index, table) = args.split_last().unwrap();
            (format!("vtbl.8 {dst}, {}, {}", list(table), index.name()), false)
        }
        "vtbx1" | "vtbx2" | "vtbx3" | "vtbx4" => {
            let (index, table) = args[1..].split_last().unwrap();
            (format!("vtbx.8 {}, {}, {}", v(0), list(table), index.name()), true)
        }

        "vcvtfp2fxs" => (format!("vcvt.s{lane}.f{lane} {dst}, {all}, #{}", imm?), false),
        "vcvtfp2fxu" => (format!("vcvt.u{lane}.f{lane} {dst}, {all}, #{}", imm?), false),
        "vcvtfxs2fp" => (format!("vcvt.f{lane}.s{lane} {dst}, {all}, #{}", imm?), false),
        "vcvtfxu2fp" => (format!("vcvt.f{lane}.u{lane} {dst}, {all}, #{}", imm?), false),

        // LLVM requires the last operand of the following intrinsics to be a constant vector, as
        // the matching instructions have an immediate. Shifts by a register calculate the same.
        // They shift to the right if the amount is negative, which is how LLVM represents right
        // shifts, too.
        "vqrshiftns" | "vqrshiftnsu" | "vqrshiftnu" | "vqshiftns" | "vqshiftnsu" | "vqshiftnu"
        | "vrshiftn" => {
            let shift = if op.starts_with("vqshift") { "vshl" } else { "vrshl" };
            let kind = if op.ends_with("nu") { "u" } else { "s" };
            let narrow = match op {
                "vrshiftn" => "vmovn.i",
                _ if op.ends_with("nsu") => "vqmovun.s",
                _ if op.ends_with("ns") => "vqmovn.s",
                _ => "vqmovn.u",
            };
            let (a, n) = (v(0), v(1));
            (format!("{shift}.{kind}{lane} {a}, {a}, {n}\n{narrow}{lane} {dst}, {a}"), false)
        }
        "vqshiftsu" => {
            // Replace negative numbers by zero, then shift as unsigned number.
            let (a, n) = (v(0), v(1));
            (
                format!(
                    "vshr.s{lane} {dst}, {a}, #{}\nvbic {a}, {a}, {dst}\nvqshl.u{lane} {dst}, {a}, {n}",
                    lane - 1
                ),
                false,
            )
        }
        "vshiftins" => {
            // Shift a mask in the same way, and insert the bits which it covers.
            let (a, b, n) = (v(0), v(1), v(2));
            (
                format!(
                    "vmov.i8 {dst}, #255\nvshl.u{lane} {dst}, {dst}, {n}\n\
                    vshl.u{lane} {b}, {b}, {n}\nvbit {a}, {b}, {dst}"
                ),
                true,
            )
        }
        _ => return None,
    })
}

/// Returns the instructions for loading or storing `regs` as structures. `r0` is the address.
fn neon_structure_instructions(
    op: &str,
    regs: &[NeonReg],
    lane_bits: u64,
    lane_index: Option<u32>,
) -> Option<String> {
    let (mnemonic, kind) = (op.get(..4)?, op.get(4..)?);
    // There is nothing to interleave for vectors with a single lane.
    let mnemonic = match (lane_bits, &mnemonic[..3]) {
        (64, "vld") => "vld1",
        (64, "vst") => "vst1",
        _ => mnemonic,
    };
    let is_q = regs[0].is_q;
    let instruction = |half: usize, suffix: &str, address: &str| {
        let list = regs.iter().map(|reg| format!("d{}{suffix}", reg.d + half)).collect::<Vec<_>>();
        format!("{mnemonic}.{lane_bits} {{{}}}, {address}\n", list.join(", "))
    };

    Some(match kind {
        // The registers of an instruction are consecutive or every other one.
        "" if is_q && regs.len() == 2 => {
            let first = regs[0].d;
            format!("{mnemonic}.{lane_bits} {{d{first}-d{}}}, [r0]\n", first + 3)
        }
        "" if is_q => instruction(0, "", "[r0]!") + &instruction(1, "", "[r0]"),
        "" => instruction(0, "", "[r0]"),
        // An instruction for a single lane can only access as many D registers as there are fields.
        "dup" if lane_bits == 64 => instruction(0, "", "[r0]"),
        "dup" if is_q => instruction(0, "[]", "[r0]") + &instruction(1, "[]", "[r0]"),
        "dup" => instruction(0, "[]", "[r0]"),
        "lane" => {
            let lanes_per_d = 64 / u32::try_from(lane_bits).unwrap();
            let index = lane_index?;
            let half = usize::try_from(index / lanes_per_d).unwrap();
            instruction(half, &format!("[{}]", index % lanes_per_d), "[r0]")
        }
        _ => return None,
    })
}

/// Loads or stores vectors one after another. The address can have any alignment.
fn codegen_neon_copy<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    address: Value,
    vectors: &[CValue<'tcx>],
    ret: CPlace<'tcx>,
) {
    let memory = Pointer::new(address);
    let flags = MemFlagsData::new().with_notrap();
    if vectors.is_empty() {
        let ty = if ret.layout().size.bytes() == 16 { types::I8X16 } else { types::F64 };
        let value = memory.load(fx, ty, flags);
        // Vectors are never SSA variables.
        ret.to_ptr().store(fx, value, flags);
        return;
    }
    let mut offset = 0;
    for vector in vectors {
        let value = asm_operand_value(fx, *vector);
        memory.offset_i64(fx, offset).store(fx, value, flags);
        offset += i64::try_from(vector.layout().size.bytes()).unwrap();
    }
}

/// Returns false if the intrinsic isn't supported.
fn codegen_neon_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    intrinsic: &str,
    args: &[Spanned<mir::Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    // The remainder of the name are the types, which are known from the operands.
    let op = intrinsic.strip_prefix("llvm.arm.neon.").unwrap().split('.').next().unwrap();
    let is_load = op.starts_with("vld");
    let is_store = op.starts_with("vst");
    let is_memory = is_load || is_store;

    // The only immediates are the number of fraction bits and the index of a lane. Loads and stores
    // have the alignment as last operand, which is always the one of a lane.
    let imm = args
        .iter()
        .rev()
        .nth(if is_memory { 1 } else { 0 })
        .and_then(|arg| crate::constant::mir_operand_get_const_val(fx, &arg.node))
        .filter(|imm| imm.size() == Size::from_bytes(4))
        .map(|imm| imm.to_u32());
    let has_imm = op.starts_with("vcvtfp2fx") || op.starts_with("vcvtfx");

    let arg_values =
        args.iter().map(|arg| codegen_operand(fx, &arg.node)).collect::<Vec<CValue<'tcx>>>();
    let vectors = arg_values
        .iter()
        .copied()
        .filter(|arg| arg.layout().ty.is_simd() || !(is_memory || has_imm))
        .collect::<Vec<_>>();

    if matches!(op, "vld1" | "vst1" | "vst1x2" | "vst1x3" | "vst1x4") {
        let address = arg_values[0].load_scalar(fx);
        codegen_neon_copy(fx, address, &vectors, ret);
        return true;
    }

    let results = if is_store { vec![] } else { neon_vector_places(fx, ret) };

    // Neither these registers nor `r0` are preserved by calls.
    let mut input_regs = NeonRegAllocator { next: 16 };
    let inputs = vectors.iter().map(|arg| input_regs.alloc(arg.layout().size)).collect::<Vec<_>>();
    let mut output_regs = NeonRegAllocator { next: 0 };
    let mut outputs =
        results.iter().map(|place| output_regs.alloc(place.layout().size)).collect::<Vec<_>>();

    let lane_ty =
        vectors.first().map(|arg| arg.layout().ty).unwrap_or_else(|| results[0].layout().ty);
    let lane = neon_lane(fx, lane_ty);

    let instructions = if is_memory {
        if is_load && !inputs.is_empty() {
            // The other lanes are unchanged.
            outputs = inputs.clone();
        }
        let regs = if is_load { &outputs } else { &inputs };
        neon_structure_instructions(op, regs, lane.0, imm)
    } else {
        neon_instructions(op, outputs[0], &inputs, lane, imm).map(|(instructions, is_tied)| {
            if is_tied {
                outputs[0] = inputs[0];
            }
            instructions
        })
    };
    let Some(instructions) = instructions else { return false };

    let mut operands = vec![];
    if is_memory {
        operands.push(CInlineAsmOperand::In {
            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::Arm(ArmInlineAsmReg::r0)),
            value: arg_values[0].load_scalar(fx),
        });
    }
    for (reg, arg) in inputs.iter().zip(&vectors) {
        operands
            .push(CInlineAsmOperand::In { reg: reg.asm_reg(), value: asm_operand_value(fx, *arg) });
    }
    for (reg, place) in outputs.iter().zip(&results) {
        operands.push(CInlineAsmOperand::Out {
            reg: reg.asm_reg(),
            late: true,
            place: Some(*place),
        });
    }

    // The function which contains the instructions also uses the registers for its operands.
    fx.inline_asm.push_str(ARM_FEATURE_DIRECTIVES);
    codegen_inline_asm_inner(
        fx,
        &[InlineAsmTemplatePiece::String(instructions.into())],
        &operands,
        InlineAsmOptions::NOSTACK,
    );
    true
}
