//! Streaming merge: complete current features, resident current tensors, and
//! verified unchanged omitted tensors from the original/previous backing save.

use super::*;

fn write_module(
    writer: &mut impl Write,
    module: &ModuleState,
    stream: usize,
    precision: StatePrecision,
) -> Result<()> {
    for layer in 0..DEPTHS[stream] {
        write_tensor(writer, &module.time_shift_by_layer[layer], precision)?;
        write_tensor(writer, &module.wkv_by_layer[layer], precision)?;
        write_tensor(writer, &module.channel_shift_by_layer[layer], precision)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn merge<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    model: &V5oOracle,
    seed: u64,
    current: Option<&RuntimeState>,
    selected_scope: &Scope,
    features: &[u8],
) -> Result<HistoryState> {
    merge_with_precision(
        reader,
        writer,
        model,
        seed,
        current,
        selected_scope,
        features,
        StatePrecision::Fp32,
        StatePrecision::Fp32,
    )
}

pub(crate) fn merge_with_precision<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    model: &V5oOracle,
    seed: u64,
    current: Option<&RuntimeState>,
    selected_scope: &Scope,
    features: &[u8],
    source_precision: StatePrecision,
    target_precision: StatePrecision,
) -> Result<HistoryState> {
    source_precision.require_loadable_into(target_precision)?;
    let empty_slots = || std::array::from_fn(|_| BTreeSet::new());
    selected_scope.validate()?;
    let expected_digest = if let Some(current) = current {
        current.validate_checkpoint()?;
        let partial = current
            .partial_checkpoint
            .as_ref()
            .context("V5o merge requires a selective runtime")?;
        if &partial.scope != selected_scope {
            bail!("V5o merge scope differs from the loaded state");
        }
        partial
            .omitted_digest
            .context("V5o partial checkpoint has no complete backing state")?
    } else {
        scope::omitted_hasher().finalize().into()
    };
    let current_slots = current
        .map(RuntimeState::all_checkpoint_slots)
        .transpose()?
        .unwrap_or_else(empty_slots);
    let current_selected = current
        .map(|s| selected_scope.slots(s))
        .transpose()?
        .unwrap_or_else(empty_slots);
    let mut source = HashReader {
        inner: reader,
        hash: Sha256::new(),
    };
    let (backing_seed, backing) = read_features(&mut source, model)?;
    if backing_seed != seed {
        bail!("V5o backing checkpoint seed differs from the selective runtime");
    }
    let backing_slots = backing
        .as_ref()
        .map(RuntimeState::all_checkpoint_slots)
        .transpose()?
        .unwrap_or_else(|| std::array::from_fn(|_| BTreeSet::new()));
    let backing_selected = backing
        .as_ref()
        .map(|s| selected_scope.slots(s))
        .transpose()?
        .unwrap_or_else(|| std::array::from_fn(|_| BTreeSet::new()));
    let history = backing
        .as_ref()
        .map_or(HistoryState::default(), RuntimeState::history);
    // Do not retain a second copy of the backing's deterministic metadata while
    // streaming its large state. The current runtime already has full metadata.
    drop(backing);
    for stream in 0..STREAMS {
        if !backing_slots[stream]
            .difference(&backing_selected[stream])
            .eq(current_slots[stream].difference(&current_selected[stream]))
        {
            bail!("V5o backing checkpoint omitted identity membership differs");
        }
    }
    let mut output = HashWriter {
        inner: writer,
        hash: Sha256::new(),
    };
    output.write_all(&(features.len() as u64).to_le_bytes())?;
    output.write_all(features)?;
    let mut omitted = scope::omitted_hasher();
    for stream in 0..STREAMS {
        if u64_from(&mut source)? != backing_slots[stream].len() as u64 {
            bail!("V5o backing recurrent count differs from feature identities");
        }
        let source_storage = if source_precision.half_stream(stream) {
            StatePrecision::Fp16
        } else {
            StatePrecision::Fp32
        };
        let target_storage = if target_precision.half_stream(stream) {
            StatePrecision::Fp16
        } else {
            StatePrecision::Fp32
        };
        output.write_all(&(current_slots[stream].len() as u64).to_le_bytes())?;
        for id in backing_slots[stream].union(&current_slots[stream]) {
            let in_backing = backing_slots[stream].contains(id);
            let in_current = current_slots[stream].contains(id);
            if in_backing && i64_from(&mut source)? != *id {
                bail!("V5o backing recurrent keys are duplicate, reordered or absent");
            }
            if in_current {
                output.write_all(&id.to_le_bytes())?;
            }
            if in_backing && !backing_selected[stream].contains(id) {
                omitted.update([stream as u8]);
                omitted.update(id.to_le_bytes());
                stream_module(
                    &mut source,
                    stream,
                    source_storage,
                    target_storage,
                    |bytes| {
                        omitted.update(bytes);
                        output.write_all(bytes)?;
                        Ok(())
                    },
                )?;
            } else {
                if in_backing {
                    // Includes selected identities removed by undo after a
                    // previous merge-save. Their obsolete tensors are omitted.
                    stream_module(&mut source, stream, source_storage, source_storage, |_| {
                        Ok(())
                    })?;
                }
                if in_current {
                    let module = current
                        .context("V5o merge has tensors without runtime state")?
                        .learned
                        .neural[stream]
                        .get(id)
                        .context("V5o merge lacks a selected recurrent tensor")?;
                    write_module(&mut output, module, stream, target_storage)?;
                }
            }
        }
    }
    let source_digest = source.hash.finalize().into();
    finish_read(reader, source_digest)?;
    let actual_digest: [u8; 32] = omitted.finalize().into();
    if actual_digest != expected_digest {
        bail!("V5o backing checkpoint omitted state differs from the loaded checkpoint");
    }
    let digest = output.hash.finalize();
    writer.write_all(&digest)?;
    Ok(history)
}
