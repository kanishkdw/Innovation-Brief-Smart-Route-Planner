# emissions.py
def compute_emissions_for_route(metrics: dict, vehicle: dict):
    """
    Simple emissions model.
    - If vehicle has 'emission_factor_kg_per_km' use that.
    - Else, if vehicle has 'fuel_efficiency_km_per_liter' and fuel carbon factor exists, compute from fuel.
    - Else fallback factor 0.2 kg CO2 per km (example).
    """
    distance = metrics.get('distance_km', 0.0)
    # try vehicle fields
    if vehicle is None:
        factor = 0.2
        return distance * factor
    if 'emission_factor_kg_per_km' in vehicle and not is_nan(vehicle['emission_factor_kg_per_km']):
        return distance * float(vehicle['emission_factor_kg_per_km'])
    if 'km_per_liter' in vehicle and not is_nan(vehicle['km_per_liter']):
        kmpl = float(vehicle['km_per_liter'])
        if kmpl > 0:
            fuel_l = distance / kmpl
            # example diesel 2.68 kg CO2 / liter
            ef = float(vehicle.get('co2_kg_per_liter', 2.68))
            return fuel_l * ef
    # fallback
    return distance * 0.2

def is_nan(x):
    try:
        import math
        return math.isnan(float(x))
    except Exception:
        return False
