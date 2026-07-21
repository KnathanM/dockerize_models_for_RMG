import logging

import numpy as np

from rmgpy.external.docker_utils import DockerHTTPClient
from rmgpy.data.thermo import ThermoDatabase
from rmgpy.thermo import ThermoData


IMAGE_NAME = "polycyclic_thermo"
CONTAINER_PORT = 8000
Tdata = (300.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1500.0)
Tmin = 300.0
Tmax = 2000.0


def load(path: str, kwargs: dict) -> DockerHTTPClient:
    minCycleOverlap = kwargs.get("minCycleOverlap", 0)
    onlyCyclics = kwargs.get("onlyCyclics", False)
    onlyHeterocyclics = kwargs.get("onlyHeterocyclics", False)
    if minCycleOverlap > 0 and not onlyCyclics and not onlyHeterocyclics:
        logging.warning('"onlyCyclics" should be True when "minCycleOverlap" is greater than zero. '
                        'Machine learning estimator is restricted to only cyclic species thermo '
                        'with the specified minimum cycle overlap.')
    elif minCycleOverlap > 0 and not onlyCyclics and onlyHeterocyclics:
        logging.warning('"onlyCyclics" should be True when "onlyHeterocyclics" is True and '
                        '"minCycleOverlap" is greater than zero. Machine learning estimator is '
                        'restricted to only heterocyclic species thermo with the specified '
                        'minimum cycle overlap.')
    elif onlyHeterocyclics and not onlyCyclics:
        logging.warning('"onlyCyclics" should be True when "onlyHeterocyclics" is True. '
                        'Machine learning estimator is restricted to only heterocyclic species thermo')
    return DockerHTTPClient(path=path, image=IMAGE_NAME, container_port=CONTAINER_PORT, kwargs=kwargs)


def estimate(species, estimator: DockerHTTPClient):
    molecule = species.molecule[0]

    if any(a.element.number not in {1, 6, 7, 7} for a in molecule.atoms):
        return None, ""
    
    if molecule.get_singlet_carbene_count() != 0:
        return None, ""
    
    min_heavy = estimator.kwargs['min_heavy_atoms'] or 1
    max_heavy = estimator.kwargs['max_heavy_atoms'] or np.inf
    min_carbon = estimator.kwargs['min_carbon_atoms'] or 0
    max_carbon = estimator.kwargs['max_carbon_atoms'] or np.inf
    min_oxygen = estimator.kwargs['min_oxygen_atoms'] or 0
    max_oxygen = estimator.kwargs['max_oxygen_atoms'] or np.inf
    min_nitrogen = estimator.kwargs['min_nitrogen_atoms'] or 0
    max_nitrogen = estimator.kwargs['max_nitrogen_atoms'] or np.inf

    element_count = molecule.get_element_count()
    n_heavy = sum(count for element, count in element_count.items() if element != 'H')

    if not (min_heavy <= n_heavy <= max_heavy):
        return None, ""
    if not (min_carbon <= element_count.get('C', 0) <= max_carbon):
        return None, ""
    if not (min_oxygen <= element_count.get('O', 0) <= max_oxygen):
        return None, ""
    if not (min_nitrogen <= element_count.get('N', 0) <= max_nitrogen):
        return None, ""
    if estimator.kwargs['only_heterocyclics'] and not molecule.is_heterocyclic():
        return None, ""
    if estimator.kwargs['only_cyclics'] and not molecule.is_cyclic():
        return None, ""
    min_cycle_overlap = estimator.kwargs['min_cycle_overlap']
    if min_cycle_overlap > 0 and molecule.get_max_cycle_overlap() < min_cycle_overlap:
        return None, ""

    if molecule.is_radical():
        def get_thermo_data(molecule) -> ThermoData:
            response = estimator.post("/predict", {"smiles": molecule.smiles})
            H298 = response["prediction"][0]
            S298 = response["prediction"][1]
            Cp = response["prediction"][2:]

            cp0 = molecule.calculate_cp0()
            cpinf = molecule.calculate_cpinf()

            thermo = ThermoData(
                Tdata=(Tdata, 'K'),
                Cpdata=(Cp, 'cal/(mol*K)'),
                H298=(H298, 'kcal/mol', 0),
                S298=(S298, 'cal/(mol*K)', 0),
                Cp0=(cp0, 'J/(mol*K)'),
                CpInf=(cpinf, 'J/(mol*K)'),
                Tmin=(300.0, 'K'),
                Tmax=(2000.0, 'K'),
                comment='ML Estimation'
            )
            return thermo
    
        thermos = [ThermoDatabase.estimate_radical_thermo_via_hbi(mol, get_thermo_data) for mol in species.molecule]
        H298s = np.array([thermo.H298.value_si for thermo in thermos])
        indices = H298s.argsort()
        species.molecule = [species.molecule[ind] for ind in indices]
        thermo0 = thermos[indices[0]]
        H298 = thermo0.H298
        S298 = thermo0.S298
        Cp = thermo0.Cpdata
    else:
        response = estimator.post("/predict", {"smiles": molecule.smiles})
        H298 = response["prediction"][0]
        S = response["prediction"][1]
        Cp = response["prediction"][2:]

    return {"H298": H298, "S298": S, "Cp": Cp, "Tdata": Tdata, "Tmin": Tmin, "Tmax": Tmax}