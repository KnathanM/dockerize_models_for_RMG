import numpy as np
from abc import ABC, abstractmethod
from typing import Generic, Sequence, TypeVar

from rdkit.Chem.rdchem import Atom, Bond


class AtomFeaturizer:
    def __init__(self):
        atomic_nums=list(range(1, 100 + 1))
        degrees=list(range(6))
        num_Hs=list(range(5))

        self.atomic_nums = {j: i for i, j in enumerate(atomic_nums)}
        self.degrees = {j: i for i, j in enumerate(degrees)}
        self.num_Hs = {j: i for i, j in enumerate(num_Hs)}

        self._subfeats: list[dict] = [
            self.atomic_nums,
            self.degrees,
            self.num_Hs,
        ]
        subfeat_sizes = [
            1 + len(self.atomic_nums),  # atomic number  + unknown pad
            1 + len(self.degrees),      # degree         + unknown pad
            1 + len(self.num_Hs),       # num Hs         + unknown pad
            8,                          # ring membership: sizes 3–10
            1,                          # scaled mass
        ]
        self.__size = sum(subfeat_sizes)

    def __len__(self) -> int:
        return self.__size

    def __call__(self, a: Atom | None) -> np.ndarray:
        x = np.zeros(self.__size, dtype=np.float32)

        if a is None:
            return x

        feats = [
            a.GetAtomicNum(),
            a.GetTotalDegree(),
            int(a.GetTotalNumHs()),
        ]
        i = 0
        for feat, choices in zip(feats, self._subfeats):
            j = choices.get(feat, len(choices))
            x[i + j] = 1
            i += len(choices) + 1

        x[i] = 0.01 * a.GetMass()
        i += 1

        for ring_size in range(3, 10 + 1):
            x[i] = int(a.IsInRingSize(ring_size))
            i += 1

        return x


class BondFeaturizer:
    def __init__(self):
        self.ring_sizes = list(range(3, 10 + 1))
        self.__size = 1 + len(self.ring_sizes)

    def __len__(self) -> int:
        return self.__size

    def __call__(self, b: Bond | None) -> np.ndarray:
        x = np.zeros(self.__size, dtype=np.float32)

        if b is None:
            x[0] = 1
            return x

        for i, size in enumerate(self.ring_sizes):
            x[1 + i] = int(b.IsInRingSize(size))

        return x