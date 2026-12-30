"""SMARTS-based torsion angle preferences for biased conformer generation."""

import json
from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Self

from rdkit import Chem

from .exceptions import OpenConfValueError


@dataclass
class TorsionRule:
    """Torsion angle rule defined by SMARTS pattern.

    Attributes:
        smarts: SMARTS pattern for matching the dihedral (atoms :1,:2,:3,:4)
        angles_deg: preferred torsion angles in degrees
        weights: sampling weights for each angle; need not sum to 1
        name: human-readable name for the rule
    """

    smarts: str
    angles_deg: list[float]
    weights: list[float] = field(default_factory=list)
    name: str = ""

    def __post_init__(self) -> None:
        """Validate and initialize default weights."""
        if not self.weights:
            self.weights = [1.0] * len(self.angles_deg)
        if len(self.weights) != len(self.angles_deg):
            msg = f"weights length ({len(self.weights)}) must match angles_deg length ({len(self.angles_deg)})"
            raise OpenConfValueError(msg)


def _load_default_rules() -> list[TorsionRule]:
    """Load the bundled torsion library JSON.

    Returns:
        Rules from the default CrystalFF library
    """
    data_path = files("openconf.data").joinpath("torsion_library.json")
    with data_path.open() as f:
        data = json.load(f)
    return [
        TorsionRule(
            smarts=r["smarts"],
            angles_deg=r["angles_deg"],
            weights=r.get("weights") or [],
            name=r.get("name", ""),
        )
        for r in data["rules"]
    ]


class TorsionLibrary:
    """Library of torsion angle preferences for biased sampling.

    Matches rotatable bonds against SMARTS patterns to determine preferred
    torsion angles. Rules are matched in order; the first match wins, so
    more specific patterns should come first.

    The default library ships 365 crystallography-derived rules
    (RDKit CrystalFF v2, J. Chem. Inf. Model. 56, 1, 2016).
    """

    def __init__(self, rules: list[TorsionRule] | None = None):
        """Initialize the torsion library.

        Args:
            rules: rules to use; bundled CrystalFF library is loaded when omitted
        """
        self.rules = rules if rules is not None else _load_default_rules()
        self._compiled: list[tuple[Chem.Mol, TorsionRule, int, int, int, int]] = []
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Pre-compile SMARTS patterns, skipping any that RDKit cannot parse.

        Also pre-computes the query-atom positions for map numbers :1, :2, :3
        and :4, since branch atoms in parentheses shift the default indices
        and make positional indexing unreliable.
        """
        for rule in self.rules:
            pattern = Chem.MolFromSmarts(rule.smarts)
            if pattern is None:
                continue
            # Find the query-atom positions for map numbers 1, 2, 3 and 4.
            pos1 = pos2 = pos3 = pos4 = None
            for i in range(pattern.GetNumAtoms()):
                m = pattern.GetAtomWithIdx(i).GetAtomMapNum()
                if m == 1:
                    pos1 = i
                elif m == 2:
                    pos2 = i
                elif m == 3:
                    pos3 = i
                elif m == 4:
                    pos4 = i
            if pos1 is None or pos2 is None or pos3 is None or pos4 is None:
                continue  # malformed pattern
            self._compiled.append((pattern, rule, pos1, pos2, pos3, pos4))

    def _match_dihedral(
        self,
        mol: Chem.Mol,
        dihedral_atoms: tuple[int, int, int, int],
    ) -> tuple[TorsionRule, tuple[int, int, int, int]] | None:
        """Return the first matching rule and its SMARTS-mapped dihedral.

        The CrystalFF patterns define 4-atom contexts that may use different
        terminal atoms from the arbitrary neighbors chosen by
        `_get_dihedral_atoms` (e.g., amide patterns always include the
        carbonyl O as atom :1).  Match on the central bond atoms :2 and :3 in
        either direction, and return the full mapped dihedral (:1-:2-:3-:4) in
        the orientation of `dihedral_atoms` so rule angles are applied to the
        atoms they were defined for.
        """
        central = (dihedral_atoms[1], dihedral_atoms[2])
        central_rev = (dihedral_atoms[2], dihedral_atoms[1])

        for pattern, rule, pos1, pos2, pos3, pos4 in self._compiled:
            for match in mol.GetSubstructMatches(pattern):
                mc = (match[pos2], match[pos3])
                if mc == central:
                    return rule, (match[pos1], match[pos2], match[pos3], match[pos4])
                if mc == central_rev:
                    return rule, (match[pos4], match[pos3], match[pos2], match[pos1])
        return None

    def get_preferred_angles(
        self,
        mol: Chem.Mol,
        dihedral_atoms: tuple[int, int, int, int],
    ) -> tuple[list[float], list[float]]:
        """Get preferred torsion angles for a dihedral.

        Args:
            mol: molecule to match
            dihedral_atoms: atom indices defining the dihedral

        Returns:
            Preferred angles and weights; falls back to generic staggered angles
            (60°/180°/300°) when no rule matches.
        """
        result = self._match_dihedral(mol, dihedral_atoms)
        if result is not None:
            rule, _mapped = result
            return rule.angles_deg.copy(), rule.weights.copy()
        # Generic fallback: staggered sp3
        return [60.0, 180.0, 300.0], [1.0, 1.0, 1.0]

    def get_preferred_angles_for_rotor(
        self,
        mol: Chem.Mol,
        dihedral_atoms: tuple[int, int, int, int],
    ) -> tuple[list[float], list[float], tuple[int, int, int, int]]:
        """Get preferred angles, weights, and the dihedral they apply to.

        The returned dihedral is the SMARTS-mapped (:1, :2, :3, :4) atoms
        oriented like `dihedral_atoms` when a rule matches, or `dihedral_atoms`
        itself when falling back to generic staggered angles.

        Args:
            mol: molecule to match
            dihedral_atoms: atom indices defining the rotor dihedral

        Returns:
            Preferred angles, weights, and dihedral atoms to apply them to
        """
        result = self._match_dihedral(mol, dihedral_atoms)
        if result is not None:
            rule, mapped = result
            return rule.angles_deg.copy(), rule.weights.copy(), mapped
        return [60.0, 180.0, 300.0], [1.0, 1.0, 1.0], dihedral_atoms

    def match_rotor(
        self,
        mol: Chem.Mol,
        dihedral_atoms: tuple[int, int, int, int],
    ) -> TorsionRule | None:
        """Return the matching TorsionRule for a rotor, or None.

        Args:
            mol: molecule to match
            dihedral_atoms: atom indices defining the dihedral

        Returns:
            Matching rule, or None if no rule matches
        """
        result = self._match_dihedral(mol, dihedral_atoms)
        return result[0] if result is not None else None

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Load a torsion library from a JSON file.

        Args:
            path: JSON file path with a `rules` list, each entry having
                `smarts`, `angles_deg`, and optionally `weights` / `name`.

        Returns:
            Torsion library loaded from file
        """
        with Path(path).open() as f:
            data = json.load(f)
        rules = [
            TorsionRule(
                smarts=r["smarts"],
                angles_deg=r["angles_deg"],
                weights=r.get("weights") or [],
                name=r.get("name", ""),
            )
            for r in data["rules"]
        ]
        return cls(rules=rules)

    def to_json(self, path: str | Path) -> None:
        """Save this library to a JSON file.

        Args:
            path: destination path
        """
        data = {
            "rules": [
                {
                    "smarts": r.smarts,
                    "angles_deg": r.angles_deg,
                    "weights": r.weights,
                    "name": r.name,
                }
                for r in self.rules
            ]
        }
        with Path(path).open("w") as f:
            json.dump(data, f, indent=2)

    def __len__(self) -> int:
        """Return number of rules in the library."""
        return len(self.rules)


@cache
def get_default_torsion_library() -> TorsionLibrary:
    """Return the cached default torsion library.

    The bundled CrystalFF-derived library is immutable in normal use, so a
    shared instance avoids repeated JSON parsing and SMARTS compilation across
    conformer-generation calls.
    """
    return TorsionLibrary()
