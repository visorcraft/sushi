//! Cross-unit shared MongrelKV admission cache and hydrated GPU residency registry.
//! Owned by `.scheduler` under `-Dunits=true` so `server_api_infer.o`, `scheduler.o`,
//! and `model_load_billing.o` share a single process-wide cache and residency mirror.

const shared_cell = @import("shared_cell.zig");
const mongrelkv = @import("mongrelkv/root.zig");

pub const hydrated_registry_cell = shared_cell.SharedOwned(
    .scheduler,
    mongrelkv.HydratedResidencyRegistry,
    "mongrelkv_hydrated_registry",
    .{},
);

pub const admission_cache_cell = shared_cell.SharedOwned(
    .scheduler,
    mongrelkv.PageAdmissionCache,
    "mongrelkv_admission_cache",
    .{},
);

pub inline fn hydratedRegistry() *mongrelkv.HydratedResidencyRegistry {
    return hydrated_registry_cell.get();
}

pub inline fn admissionCache() *mongrelkv.PageAdmissionCache {
    return admission_cache_cell.get();
}
