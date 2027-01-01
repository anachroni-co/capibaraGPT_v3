"""Compatibility imports for the shared CPU-only scan profile catalog."""
from scan_profiles.catalog import (
    SCHEMA_VERSION as SCHEMA_VERSION,
    MAX_REPORT_BYTES as MAX_REPORT_BYTES,
    MAX_SEEDS as MAX_SEEDS,
    MIN_SEEDS as MIN_SEEDS,
    canonical as canonical,
    read_json as read_json,
    runtime_identity as runtime_identity,
    validate_target as validate_target,
    validate_report as validate_report,
    ScanProfileCatalog as ScanProfileCatalog,
)
