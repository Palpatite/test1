"""Desktop geometry profiles and the result roots eligible for library indexing."""
from geometry.pixel_design import ROOT, load_geometry


RESULT_ROOTS = ('optimization_results', 'optimization_results_BV', 'optimization_results_41x40',
                 'optimization_results_41x40_BV', 'optimization_results_41x40_LC', 'optimization_results_41x40_LC4',
                 'optimization_results_100um_51x50', 'optimization_results_100um_51x50_BV')


def active_geometries(loader=load_geometry):
    """Desktop profiles in display order. Return fresh dictionaries for each caller."""
    return (loader(), loader(ROOT/'config/pixel_geometry_41x40.json'),
            loader(ROOT/'config/pixel_geometry_100um_51x50.json'))
