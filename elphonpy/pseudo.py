def get_pseudos(structure, pseudo_dict):
    
    """
    Retrieves pseudopotentials for calculations; returns dict of pseudopotential file names, min_ecutwfc, min_ecutrho for calculations

    Args:
        structure (Pymatgen Structure or IStructure): Input structure.
        pseudo_dict (dict): A dict of the pseudopotentials to use. Default to None.
        
    Returns:
        pseudopotentials (dict): dictionary of pseudopotentials for input structure.
        min_ecutwfc (float): minimum ecutwfc recommended for input structure with given pseudopotentials in Ry.
        min_ecutrho (float): minimum ecutrho recommended for input structure with given pseudopotentials in Ry.
    """
        
    atom_list = list(structure.symbol_set)
    
    pseudopotentials = {}
    max_ecutwfc = 0
    max_ecutrho = 0
    for atom in atom_list:
        pseudo = pseudo_dict[atom]['pseudo']
        pseudopotentials.update({f'{atom}':pseudo_dict[atom]['pseudo']})
        
        if int(pseudo_dict[atom]['ecutwfc [Ry]']) > max_ecutwfc:
            min_ecutwfc = int(pseudo_dict[atom]['ecutwfc [Ry]'])
        if int(pseudo_dict[atom]['ecutrho [Ry]']) > max_ecutrho:
            min_ecutrho = int(pseudo_dict[atom]['ecutrho [Ry]'])
    
    return pseudopotentials, min_ecutwfc, min_ecutrho

def get_num_valence(structure, pseudo_dict):
    num_valence = 0
    for site in structure.sites:
        num_valence += pseudo_dict[str(site.specie)]['num_valence']
        
    return num_valence