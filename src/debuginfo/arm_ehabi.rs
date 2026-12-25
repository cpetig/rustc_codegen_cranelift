//! Unwind tables for 32-bit Arm (`.ARM.exidx` and `.ARM.extab`), which uses these instead of
//! `.eh_frame`.
//!
//! See <https://github.com/ARM-software/abi-aa/blob/main/ehabi32/ehabi32.rst>.

use cranelift_codegen::isa::unwind::{UnwindInfo, UnwindInfoKind, arm_ehabi};
use cranelift_object::ObjectProduct;
use object::read::elf::ElfFile32;
use object::write::{Relocation, SectionId, SymbolId};
use object::{
    Endianness, Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags,
    RelocationTarget, SectionFlags, SectionKind, SymbolKind, SymbolScope, elf,
};
use rustc_data_structures::fx::FxIndexMap;

use crate::prelude::*;

pub(super) struct EhabiTables {
    eh_personality: String,
    eh_personality_id: Option<FuncId>,
    functions: Vec<FunctionInfo>,
}

struct FunctionInfo {
    func_id: FuncId,
    unwind_info: arm_ehabi::UnwindInfo,
    /// The table for the personality function, if the function has exception handlers.
    except_table: Option<Vec<u8>>,
}

/// A section with 4-byte aligned entries.
struct TableSection {
    id: SectionId,
    big_endian: bool,
}

impl TableSection {
    fn append(&self, product: &mut ObjectProduct, words: &[u32]) -> u64 {
        let bytes: Vec<u8> = words
            .iter()
            .flat_map(|word| if self.big_endian { word.to_be_bytes() } else { word.to_le_bytes() })
            .collect();
        product.object.append_section_data(self.id, &bytes, 4)
    }

    /// Note: The addend has to be in the section already.
    fn add_reloc(
        &self,
        product: &mut ObjectProduct,
        offset: u64,
        symbol: SymbolId,
        r_type: elf::RelocationType,
    ) {
        let flags = RelocationFlags::Elf { r_type };
        product
            .object
            .add_relocation(self.id, Relocation { offset, symbol, addend: 0, flags })
            .unwrap();
    }
}

impl EhabiTables {
    pub(super) fn new(eh_personality: &str) -> Self {
        EhabiTables {
            eh_personality: eh_personality.to_owned(),
            eh_personality_id: None,
            functions: vec![],
        }
    }

    pub(super) fn add_function(
        &mut self,
        module: &mut dyn Module,
        func_id: FuncId,
        context: &Context,
        except_table: Option<Vec<u8>>,
    ) {
        let Some(UnwindInfo::ArmEhabi(unwind_info)) = context
            .compiled_code()
            .unwrap()
            .create_unwind_info_of_kind(module.isa(), UnwindInfoKind::ArmEhabi)
            .unwrap()
        else {
            unreachable!();
        };

        if except_table.is_some() && self.eh_personality_id.is_none() {
            // FIXME use eh_personality lang item instead
            let ptr_ty = module.target_config().pointer_type();
            let sig = Signature {
                params: vec![
                    AbiParam::new(types::I32),
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                ],
                returns: vec![AbiParam::new(types::I32)],
                ..Signature::new(module.target_config().default_call_conv)
            };
            self.eh_personality_id =
                Some(module.declare_function(&self.eh_personality, Linkage::Import, &sig).unwrap());
        }

        self.functions.push(FunctionInfo { func_id, unwind_info, except_table });
    }

    /// Writes the tables. Returns the sections that belong to each section with functions.
    pub(super) fn emit(
        self,
        product: &mut ObjectProduct,
        big_endian: bool,
    ) -> FxHashMap<SectionId, Vec<SectionId>> {
        // The index of the functions in a section has to be sorted.
        let mut sections = FxIndexMap::<SectionId, Vec<(u64, FunctionInfo)>>::default();
        for function in self.functions {
            let symbol = product.object.symbol(product.function_symbol(function.func_id));
            let section = symbol.section.id().unwrap();
            // Without the Thumb bit
            let offset = symbol.value & !1;
            sections.entry(section).or_default().push((offset, function));
        }

        let mut table_sections = FxHashMap::default();
        for (text, mut functions) in sections {
            functions.sort_by_key(|&(offset, _)| offset);

            // A function symbol would add the Thumb bit to the address, which shifts everything
            // that is relative to the start of the function.
            let text_symbol = product.object.section_symbol(text);
            let index = add_section(
                product,
                text,
                ".ARM.exidx",
                elf::SHT_ARM_EXIDX,
                elf::SHF_ALLOC | elf::SHF_LINK_ORDER,
                big_endian,
            );
            let mut table = None;

            for (func_offset, function) in functions {
                let inline_entry = match function.except_table {
                    Some(_) => None,
                    None => function.unwind_info.inline_entry(),
                };
                let func_offset = u32::try_from(func_offset).unwrap();
                if let Some(entry) = inline_entry {
                    let offset = index.append(product, &[func_offset, entry]);
                    index.add_reloc(product, offset, text_symbol, elf::R_ARM_PREL31);
                    // Make sure that this standard personality function gets linked.
                    let personality = standard_personality(product, "__aeabi_unwind_cpp_pr0");
                    index.add_reloc(product, offset, personality, elf::R_ARM_NONE);
                    continue;
                }

                let table = table.get_or_insert_with(|| {
                    add_section(
                        product,
                        text,
                        ".ARM.extab",
                        elf::SHT_PROGBITS,
                        elf::SHF_ALLOC,
                        big_endian,
                    )
                });
                let entry = if let Some(except_table) = function.except_table {
                    let entry = table.append(product, &[0]);
                    let personality = product.function_symbol(self.eh_personality_id.unwrap());
                    table.add_reloc(product, entry, personality, elf::R_ARM_PREL31);
                    table.append(product, &function.unwind_info.generic_entry());
                    product.object.append_section_data(table.id, &except_table, 4);
                    entry
                } else {
                    let entry = table.append(product, &function.unwind_info.compact_entry());
                    let personality = standard_personality(product, "__aeabi_unwind_cpp_pr1");
                    table.add_reloc(product, entry, personality, elf::R_ARM_NONE);
                    entry
                };
                let offset = index.append(product, &[func_offset, u32::try_from(entry).unwrap()]);
                index.add_reloc(product, offset, text_symbol, elf::R_ARM_PREL31);
                let table_symbol = product.object.section_symbol(table.id);
                index.add_reloc(product, offset + 4, table_symbol, elf::R_ARM_PREL31);
            }

            let ids = [Some(index), table].into_iter().flatten().map(|section| section.id);
            table_sections.insert(text, ids.collect());
        }
        table_sections
    }
}

fn add_section(
    product: &mut ObjectProduct,
    text: SectionId,
    name: &str,
    sh_type: elf::SectionType,
    sh_flags: elf::SectionFlags,
    big_endian: bool,
) -> TableSection {
    let mut name = name.as_bytes().to_vec();
    if let Some(suffix) = product.object.section(text).name().unwrap().strip_prefix(".text") {
        name.extend(suffix.as_bytes());
    }
    let id = product.object.add_section(vec![], name, SectionKind::ReadOnlyData);
    *product.object.section_flags_mut(id) = SectionFlags::Elf { sh_type, sh_flags };
    TableSection { id, big_endian }
}

fn standard_personality(product: &mut ObjectProduct, name: &str) -> SymbolId {
    product.object.symbol_id(name.as_bytes()).unwrap_or_else(|| {
        product.object.add_symbol(object::write::Symbol {
            name: name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Unknown,
            weak: false,
            section: object::write::SymbolSection::Undefined,
            flags: object::SymbolFlags::None,
        })
    })
}

/// Sets the `sh_link` field of each `.ARM.exidx` section to the section with the functions that it
/// describes. Linkers rely on it, but [`object::write::Object`] doesn't support it.
pub(crate) fn link_index_sections(object_file: &mut [u8]) {
    // In `Elf32_Ehdr` and `Elf32_Shdr`
    const E_SHOFF: usize = 32;
    const SH_LINK: usize = 24;
    const SIZE_OF_SHDR: usize = 40;

    let file = ElfFile32::<Endianness>::parse(&*object_file).unwrap();
    let endian = file.endian();
    let links: Vec<_> = file
        .sections()
        .filter(|section| section.elf_section_header().sh_type.get(endian) == elf::SHT_ARM_EXIDX)
        .map(|section| {
            // The start of the first entry is the address of a function.
            let text = section
                .relocations()
                .find_map(|(offset, reloc)| match (offset, reloc.flags(), reloc.target()) {
                    (
                        0,
                        RelocationFlags::Elf { r_type: elf::R_ARM_PREL31 },
                        RelocationTarget::Symbol(symbol),
                    ) => file.symbol_by_index(symbol).unwrap().section_index(),
                    _ => None,
                })
                .unwrap();
            (section.index().0, u32::try_from(text.0).unwrap())
        })
        .collect();

    let read_u32 = |bytes: &[u8]| match endian {
        Endianness::Little => u32::from_le_bytes(bytes.try_into().unwrap()),
        Endianness::Big => u32::from_be_bytes(bytes.try_into().unwrap()),
    };
    let headers = read_u32(&object_file[E_SHOFF..][..4]) as usize;
    for (section, link) in links {
        let link = match endian {
            Endianness::Little => link.to_le_bytes(),
            Endianness::Big => link.to_be_bytes(),
        };
        object_file[headers + section * SIZE_OF_SHDR + SH_LINK..][..4].copy_from_slice(&link);
    }
}
