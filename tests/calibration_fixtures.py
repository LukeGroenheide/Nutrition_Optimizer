"""Explicit synthetic authority; never used to scope a production observation."""
from dataclasses import replace
from nutrition_optimizer.serving_presentation import DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS, PresentationCalibrationRegistry


def calibration_for(food):
    observed=DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS.calibrations[0]
    serving=food.record.serving
    if (food.source_identifier!=observed.source_identifier or serving.quantity!=observed.expected_serving_quantity
        or not serving.unit or serving.unit.strip().casefold()!=observed.expected_serving_unit.casefold()):
        return None
    return replace(DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS.calibrations[0],
        scope_policy='exact_version', scope_content_signature=food.content_signature,
        scope_station_name=food.occurrence.station_name,
        scope_station_concept_id=food.occurrence.station_concept_id)


# Mechanical legacy tests intentionally exercise a declared source-serving
# scope across unrelated synthetic versions/stations. Production has no such grant.
SYNTHETIC_CALIBRATIONS = PresentationCalibrationRegistry(tuple(replace(c,
    scope_policy='source_serving', scope_any_station=True) for c in DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS.calibrations))


def install_synthetic_registry(test):
    from unittest.mock import patch
    patcher=patch('nutrition_optimizer.recommendation_rendering.DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS', SYNTHETIC_CALIBRATIONS)
    patcher.start(); test.addCleanup(patcher.stop)
