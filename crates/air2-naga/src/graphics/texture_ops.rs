// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Texture read, storage write, and dimension/mip/layer query lowering.

use air2_core::air_ir::{TypeId, ValueId};
use air2_core::error::AirError;
use air2_core::graphics_ir::{TextureDim, TextureSampleKind};

use crate::air2naga::LowerCtx;

use super::ResolvedTexture;

impl<'a> LowerCtx<'a> {
    pub(super) fn emit_texture_read(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture read intrinsic '{name}' missing arguments"
            )));
        }
        let ResolvedTexture {
            image,
            dim,
            sample_kind,
            is_storage,
            ..
        } = self.resolve_texture_handle(args[0], out)?;
        let is_depth = name.starts_with("air.read_depth_");
        let is_array = name.contains("_array.") || name.contains("_array_");
        let is_cube = name.contains("_cube.") || name.contains("_cube_");

        // args[0] = tex, args[1] = read_sampler (ignored), optional i32 comp for depth.
        let mut idx = 2usize;
        if is_depth {
            idx += 1;
        }
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing coordinate arg")))?;
        idx += 1;
        let coordinate = self.eval_value(coord_vid, out)?;

        let array_index = if is_array || is_cube {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing array/face index arg")))?;
            idx += 1;
            Some(self.eval_value(av, out)?)
        } else {
            None
        };

        // Non-cube reads have an offset vector arg before lod: `(coord, offset, lod, flags)`.
        if !is_cube {
            idx += 1;
        }

        let level = if is_storage || dim == TextureDim::D2Ms {
            None
        } else if let Some(&lod_vid) = args.get(idx) {
            Some(self.eval_value(lod_vid, out)?)
        } else {
            Some(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))))
        };

        let sample = if dim == TextureDim::D2Ms {
            let s = args
                .get(idx)
                .map(|&sv| self.eval_value(sv, out))
                .transpose()?
                .unwrap_or_else(|| {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
                });
            Some(s)
        } else {
            None
        };

        let loaded = self.emit_expr(
            out,
            naga::Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            },
        );

        if let Some(r) = result {
            let wrapped = self.wrap_texture_residency_result(loaded, ret_ty, sample_kind, out)?;
            self.bind_val(r, wrapped, out);
        }
        Ok(())
    }

    pub(super) fn emit_texture_write(
        &mut self,
        name: &str,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture write intrinsic '{name}' missing arguments"
            )));
        }
        let ResolvedTexture {
            image,
            sample_kind,
            storage_format: storage_fmt,
            ..
        } = self.resolve_texture_handle(args[0], out)?;
        let is_array = name.contains("_array.") || name.contains("_array_");
        let is_cube = name.contains("_cube.") || name.contains("_cube_");

        let mut idx = 1usize;
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing coordinate arg")))?;
        idx += 1;
        let coordinate = self.eval_value(coord_vid, out)?;

        let array_index = if is_array || is_cube {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing array/face index arg")))?;
            idx += 1;
            Some(self.eval_value(av, out)?)
        } else {
            None
        };

        let val_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing value arg")))?;
        let mut value = self.eval_value(val_vid, out)?;
        let wants_sint = matches!(
            storage_fmt,
            Some(
                naga::StorageFormat::R32Sint
                    | naga::StorageFormat::Rg32Sint
                    | naga::StorageFormat::Rgba32Sint
                    | naga::StorageFormat::Rgba16Sint
                    | naga::StorageFormat::Rgba8Sint
            )
        ) || (storage_fmt.is_none() && sample_kind == TextureSampleKind::Sint);
        if wants_sint {
            value = self.bitcast_kind(value, naga::ScalarKind::Sint, out);
        } else {
            value = self.ensure_f32_expr(value, out);
        }

        out.push(
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            },
            naga::Span::UNDEFINED,
        );
        Ok(())
    }

    pub(super) fn emit_texture_query(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        _ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let Some(r) = result else {
            return Ok(());
        };
        let &tex_vid = args
            .first()
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing texture arg")))?;
        let ResolvedTexture {
            image,
            dim,
            is_storage,
            ..
        } = self.resolve_texture_handle(tex_vid, out)?;

        if name.starts_with("air.get_num_mip_levels_") || name.starts_with("air.get_num_mipmaps_") {
            let val = if is_storage {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)))
            } else {
                self.emit_expr(
                    out,
                    naga::Expression::ImageQuery {
                        image,
                        query: naga::ImageQuery::NumLevels,
                    },
                )
            };
            self.bind_val(r, val, out);
            return Ok(());
        }

        if name.starts_with("air.get_array_size_") {
            let val = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumLayers,
                },
            );
            self.bind_val(r, val, out);
            return Ok(());
        }

        if name.starts_with("air.get_num_samples_") {
            let val = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumSamples,
                },
            );
            self.bind_val(r, val, out);
            return Ok(());
        }

        // Width / Height / Depth queries.
        let level = if is_storage || dim == TextureDim::D2Ms {
            None
        } else if let Some(&lod_vid) = args.get(1) {
            Some(self.eval_value(lod_vid, out)?)
        } else {
            None
        };
        let dims = self.emit_expr(
            out,
            naga::Expression::ImageQuery {
                image,
                query: naga::ImageQuery::Size { level },
            },
        );
        let val = if matches!(dim, TextureDim::D1 | TextureDim::D1Array) {
            dims
        } else {
            let comp_idx = if name.starts_with("air.get_height_") {
                1
            } else if name.starts_with("air.get_depth_") {
                2
            } else {
                0
            };
            self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: dims,
                    index: comp_idx,
                },
            )
        };
        self.bind_val(r, val, out);
        Ok(())
    }

}
