//! SSA analysis

use rustc_index::IndexVec;
use rustc_middle::mir::visit::{PlaceContext, Visitor};

use crate::prelude::*;
use crate::value_and_place::scalar_field;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SsaKind {
    NotSsa,
    MaybeSsa,
}

impl SsaKind {
    pub(crate) fn is_ssa<'tcx>(self, fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> bool {
        self == SsaKind::MaybeSsa && (fx.clif_type(ty).is_some() || fx.clif_pair_type(ty).is_some())
    }
}

/// Finds the locals that need a stack slot even if their type fits in one or two SSA variables:
/// those of which the address is taken and those with a part that isn't a separate variable.
pub(crate) fn analyze(fx: &FunctionCx<'_, '_, '_>) -> IndexVec<Local, SsaKind> {
    let flag_map = fx.mir.local_decls.iter().map(|_| SsaKind::MaybeSsa).collect();
    let mut analyzer = Analyzer { fx, flag_map };
    analyzer.visit_body(fx.mir);
    analyzer.flag_map
}

struct Analyzer<'a, 'm, 'clif, 'tcx> {
    fx: &'a FunctionCx<'m, 'clif, 'tcx>,
    flag_map: IndexVec<Local, SsaKind>,
}

impl<'tcx> Analyzer<'_, '_, '_, 'tcx> {
    /// Returns whether `place` and, when `aggregate` is given, all its fields that get assigned are
    /// accessible when the local is stored in SSA variables.
    fn is_accessible(
        &self,
        place: &Place<'tcx>,
        aggregate: Option<(&mir::AggregateKind<'tcx>, usize)>,
    ) -> bool {
        let fx = self.fx;
        let mut layout = fx.layout_of(fx.monomorphize(fx.mir.local_decls[place.local].ty));
        if !matches!(layout.backend_repr, BackendRepr::Scalar(_) | BackendRepr::ScalarPair { .. }) {
            return true; // Always in memory
        }

        for elem in place.projection {
            match elem {
                // Everything after a dereference is in memory
                PlaceElem::Deref => return true,
                PlaceElem::Field(field, _) => match scalar_field(fx, layout, field) {
                    Some((_, field_layout)) if field_layout.is_zst() => return true,
                    Some((_, field_layout)) => layout = field_layout,
                    None => return false,
                },
                PlaceElem::Downcast(_, variant) => layout = layout.for_variant(fx, variant),
                _ => return false,
            }
        }

        match aggregate {
            None | Some((mir::AggregateKind::RawPtr(..), _)) => true,
            Some((mir::AggregateKind::Array(_), _)) => layout.is_zst(),
            Some((&mir::AggregateKind::Adt(_, variant, _, _, Some(active_field)), _)) => {
                scalar_field(fx, layout.for_variant(fx, variant), active_field).is_some()
            }
            Some((kind, field_count)) => {
                if let mir::AggregateKind::Adt(_, variant, ..) = *kind {
                    layout = layout.for_variant(fx, variant);
                }
                (0..field_count).all(|i| scalar_field(fx, layout, FieldIdx::new(i)).is_some())
            }
        }
    }
}

impl<'tcx> Visitor<'tcx> for Analyzer<'_, '_, '_, 'tcx> {
    fn visit_place(&mut self, place: &Place<'tcx>, context: PlaceContext, _location: Location) {
        // Only the pointer is used when the place starts with a dereference.
        let address_taken = context.is_borrow() || context.is_address_of();
        if (address_taken && !place.is_indirect_first_projection())
            || !self.is_accessible(place, None)
        {
            self.flag_map[place.local] = SsaKind::NotSsa;
        }
    }

    fn visit_assign(&mut self, place: &Place<'tcx>, rvalue: &Rvalue<'tcx>, location: Location) {
        if let Rvalue::Aggregate(kind, operands) = rvalue
            && !self.is_accessible(place, Some((&**kind, operands.len())))
        {
            self.flag_map[place.local] = SsaKind::NotSsa;
        }
        self.super_assign(place, rvalue, location);
    }
}
