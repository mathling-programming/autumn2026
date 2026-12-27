from abc import abstractmethod
from collections.abc import MutableSequence, Sequence

import functools

class BitInterface(Sequence):

    @abstractmethod
    def __int__(self):
        ...

    @abstractmethod
    def __mod__(self, other):
        ...

    @abstractmethod
    def __invert__(self):
        ...

    @abstractmethod
    def __and__(self, other):
        ...

    def __rand__(self, other):
        return self & other
        
    @abstractmethod
    def __or__(self, other):
        ...
        
    def __ror__(self, other):
        return self | other

    @abstractmethod
    def __xor__(self, other):
        ...

    def __rxor__(self, other):
        return self ^ other

    @abstractmethod
    def __lshift__(self, shift):
        ...

    @abstractmethod
    def __rshift__(self, shift):
        ...

    @abstractmethod
    def __sub__(self, other):
        ...

    @classmethod
    @abstractmethod
    def _convert(cls, value):
        ...

    @classmethod
    @abstractmethod
    def make_empty(cls, size):
        ...

    @classmethod
    def make(cls, value, size=None):
        if isinstance(value, cls):
            return value % size
        auto_size, *result = cls._convert(value)
        if size is None:
            size = auto_size
        elif auto_size > size:
            raise ValueError("value is too large")
        return cls(size, *result)

    @classmethod
    def __convert_item_thunk(cls, v, x):
        i, elt = x
        return cls._convert_item(i, elt, *v)

    @classmethod
    @abstractmethod
    def _convert_item(cls, i, elt, *state):
        ...

    _ZERO : Sequence

    @classmethod
    def _convert_sequence(cls, value):
        result = functools.reduce(cls.__convert_item_thunk,
                                  enumerate(value), cls._ZERO)
        return len(value), *result

    @classmethod
    def from_pattern2d(cls, pattern, value):
        seq = []
        for pline, vline in zip(pattern.splitlines(), value.splitlines(), strict=True):
            for pc, vc in zip(pline, vline.ljust(len(pline)), strict=True):
                if pc.isspace():
                    if not vc.isspace():
                        raise ValueError("value {value!r} does not conform to a pattern")
                else:
                    seq.append(cls._pattern_char(pc, vc))
        return cls.make(seq)

    def to_pattern2d(self, pattern):
        result = ""
        i = 0
        for p in pattern:
            if p.isspace():
                result += p
            else:
                result += self._char_pattern(self[i], p)
                i += 1
        if i != self.size:
            raise ValueError(f"not enough characters in pattern {pattern!r}")
        return result

    @classmethod
    @abstractmethod
    def _pattern_char(cls, pc, vc):
        ...

    @classmethod
    @abstractmethod
    def _char_pattern(cls, v, pc):
        ...

    def weighted_sum(self, weights):
        return sum(x[1] for x in zip(self, weights, strict=True) if x[0])

class MutableBitInterface(BitInterface, MutableSequence):

    @abstractmethod
    def __imod__(self, other):
        ...

    @abstractmethod
    def __iand__(self, other):
        ...

    @abstractmethod
    def __ior__(self, other):
        ...

    @abstractmethod
    def __ixor__(self, other):
        ...

    @abstractmethod    
    def __ilshift__(self, shift):
        ...

    @abstractmethod
    def __irshift__(self, shift):
        ...

@functools.total_ordering
class AbstractBVector(BitInterface):

    def __init__(self, size, bits):
        self.size = size
        self.bits = bits

    @classmethod
    def make_empty(cls, size):
        return cls(size, 0)

    @functools.singledispatchmethod
    @classmethod
    def _convert(cls, value):
        raise TypeError("cannot convert a value to a bitvector")

    @_convert.register
    @classmethod
    def _(cls, value: int):
        return value.bit_length(), value

    @_convert.register
    @classmethod
    def _(cls, value: str):
        return len(value.strip()), int(value, base=2)

    @_convert.register
    @classmethod
    def _(cls, value: BitInterface):
        return len(value), int(value)

    @_convert.register
    @classmethod
    def _(cls, value: Sequence):
        return cls._convert_sequence(value)

    _ZERO = (0,)

    @classmethod
    def _convert_item(cls, i, elt, value):
        if elt:
            value |= 1 << i
        return (value,)

    @classmethod
    def _pattern_char(cls, pc, vc):
        if vc.isspace():
            return False
        if pc == vc:
            return True
        raise ValueError(f"value {vc!r} does not conform to a pattern {pc!r}")

    @classmethod
    def _char_pattern(cls, v, pc):
        return pc if v else " "
    
    @property
    def mask(self):
        return (1 << self.size) - 1

    def __eq__(self, other):
        if not isinstance(other, AbstractBVector):
            return NotImplemented
        return (self.size, self.bits) == (other.size, other.bits)

    def __lt__(self, other):
        if not isinstance(other, AbstractBVector):
            return NotImplemented
        return (self.size, self.bits) < (other.size, other.bits)

    def __str__(self):
        return f"{self.bits:>0{self.size}b}"

    def __repr__(self):
        return f"{type(self).__name__}({self.size}, {bin(self.bits)})"
    
    def __bool__(self):
        return bool(self.bits)

    def __int__(self):
        return self.bits

    @functools.singledispatchmethod
    def _make_index(self, index):
        raise TypeError("unsupported index type")

    @_make_index.register
    def _(self, index: int):
        start, _stop, _step = slice(index, None).indices(self.size)
        if start >= self.size:
            raise IndexError("index is too large")
        return start, start, 0, 0

    @_make_index.register
    def _(self, index: slice):
        start, stop, step = index.indices(self.size)
        stripe = (abs(stop - start) + abs(step) - 1) // abs(step)
        return start, stop, step, stripe

    def __getitem__(self, n):
        start, stop, step, new_size = self._make_index(n)
        if not step:
            return bool(self.bits & (1 << start))
        if step == 1:
            mask = (1 << new_size) - 1
            new_bits = (self.bits >> start) & mask
            return type(self)(new_size, new_bits)
        new_bits = 0
        for j, i in enumerate(range(start, stop, step)):
            if self.bits & (1 << i):
               new_bits |= (1 << j)
        return type(self)(new_size, new_bits)

    def __len__(self):
        return self.size

    def __iter__(self):
        v = self.bits
        for i in range(self.size):
            yield bool(v & 1)
            v >>= 1

    def __reversed__(self):
        for i in range(self.size, 0, -1):
            yield bool(self.bits & (1 << (i - 1)))

    def __add__(self, other):
        if isinstance(other, BDelta):
            return other(self)
        other = self.make(other)
        new_size = self.size + other.size
        new_bits = self.bits | (other.bits << self.size)
        return type(self)(new_bits, new_size)

    def __radd__(self, other):
        return type(self)(other) + self

    def __mul__(self, other):
        new_size = self.size * other
        new_bits = 0
        for i in range(other):
            new_bits <<= self.size
            new_bits |= self.bits
        return type(self)(new_bits, new_size)

    def __rmul__(self, other):
        return self * other

    def __mod__(self, new_size):
        if new_size is None or new_size == self.size:
            return self
        new_bits = self.bits & ((1 << new_size) - 1)
        return type(self)(new_size, new_bits)

    def __invert__(self):
        return type(self)(self.size, ~self.bits & self.mask)

    def __and__(self, other):
        other = self.make(other, self.size)
        return type(self)(self.size, self.bits & other.bits)

    def __or__(self, other):
        other = self.make(other, self.size)
        return type(self)(self.size, self.bits | other.bits)

    def __xor__(self, other):
        other = self.make(other, self.size)
        return type(self)(self.size, self.bits ^ other.bits)

    def __sub__(self, other):
        other = self.make(other, self.size)
        diff = self.bits ^ other.bits
        return BDelta(self.size,
                      ~self.bits & diff,
                      self.bits & diff)

    def __lshift__(self, shift):
        shift %= self.size
        return type(self)(self.size,
                          (self.bits << shift) & self.mask |
                          (self.bits >> (self.size - shift)))

    def __rshift__(self, shift):
        return self << -shift

    def __contains__(self, other):
        other = self.make(other)
        if other.size > self.size:
            return False
        if not other.size:
            return True
        for i in range((self.size - other.size) + 1):
            if (other.mask & self.bits) == (other.bits << i):
                return True
        return False

    def count(self, v):
        if v:
            return self.bits.bit_count()
        return (~self.bits & self.mask).bit_count()

class BVector(AbstractBVector):

    def __hash__(self):
        return hash((self.size, self.bits))

    @classmethod
    def make(cls, value, size=None):
        if isinstance(value, cls) and (size is None or size == len(value)):
            return value
        return super().make(value, size)

class MutableBVector(AbstractBVector, MutableBitInterface):

    def __setitem__(self, n, value):
        start, stop, step, stripe = self._make_index(n)
        if not step:
            if value:
                self.bits |= 1 << n
            else:
                self.bits &= ~(1 << n)
            return
        if isinstance(value, bool):
            if not value:
                value = 0
            else:
                value = (1 << stripe) - 1
        if step == 1:
            other = self.make(value)
            new_bits = self.bits & ((1 << start) - 1)
            new_bits |= other.bits << start
            new_bits |= (self.bits >> stop) << (start + other.size)
            new_size = self.size + other.size - stripe
            self.size = new_size
            self.bits = new_bits
            return
        other = self.make(value, stripe)
        for j, i in enumerate(range(start, stop, step)):
            if other[j]:
                self.bits |= (1 << i)
            else:
                self.bits &= ~(1 << i)

    def __delitem__(self, n):
        if not isinstance(n, int):
            self[n] = []
        elif n == -1:
            self[n:len(self)] = []
        else:
            self[n:n + 1] = []

    def insert(self, n, v):
        self[n:n] = [v]

    def __iadd__(self, other):
        other = self.make(other)
        self.bits <<= self.size
        self.size += other.size
        self.bits |= other.bits
        return self

    def __imul__(self, other):
        new_size = self.size * other
        new_bits = 0
        for i in range(other):
            new_bits <<= self.size
            new_bits |= self.bits
        self.size = new_size
        self.bits = new_bits
        return self

    def __imod__(self, other):
        self.bits &= ((1 << other) - 1)
        self.size = other
        return self

    def __iand__(self, other):
        other = self.make(other, self.size)
        self.bits &= other.bits
        return self

    def __ior__(self, other):
        other = self.make(other, self.size)
        self.bits |= other.bits
        return self

    def __ixor__(self, other):
        other = self.make(other, self.size)
        self.bits ^= other.bits
        return self
            
    def __ilshift__(self, shift):
        shift %= self.size
        self.bits = ((self.bits << shift) & self.mask |
                          (self.bits >> (self.size - shift)))
        return self

    def __irshift__(self, shift):
        self <<= -shift
        return self

class Conflict(Exception):

    def __init__(self, bits):
        self.bits = bits

@functools.total_ordering
class BDelta(BitInterface):

    _BVECTOR_CLASS = BVector

    def __init__(self, size, false, true):
        self.false = self._BVECTOR_CLASS.make(false, size)  
        self.true = self._BVECTOR_CLASS.make(true, size)

    @classmethod
    def make_empty(cls, size):
        return cls(size, 0, 0)

    @property
    def size(self):
        return len(self.false)

    @property
    def mask(self):
        return self.true | self.false

    @property
    def unchanged(self):
        return ~self.true & ~self.false

    @property
    def definite(self):
        return self.true ^ self.false

    @property
    def conflict(self):
        return self.true & self.false

    @property
    def complete(self):
        return not(self.unchanged)

    @functools.singledispatchmethod
    @classmethod
    def _convert(cls, value):
        raise TypeError("invalid value for a delta")

    @_convert.register
    @classmethod
    def _(cls, value: int | AbstractBVector):
        vec = cls._BVECTOR_CLASS.make(value)
        return len(vec), int(~vec), vec

    _CHAR_TO_ELT = {
        "0": False,
        "1": True,
        "X": None,
        "x": None,
        "?": Conflict,
    }

    _ELT_TO_CHAR = { v: k for k, v in _CHAR_TO_ELT.items() }

    @_convert.register
    @classmethod
    def _(cls, value: str):
        return cls._convert_sequence([cls._CHAR_TO_ELT[c]
                                      for c in reversed(value)
                                      if not c.isspace()])
    
    @_convert.register
    @classmethod
    def _(cls, value: Sequence):
        return cls._convert_sequence(value)

    _ZERO = (0, 0)

    @classmethod
    def _convert_item(cls, idx, elt, false, true):
        if elt:
            true |= 1 << idx
        if elt is Conflict or (not elt and elt is not None):
            false |= 1 << idx
        return false, true

    @classmethod
    def _pattern_char(cls, pc, vc):
        if vc in ("x", "X"):
            return None
        if vc == "?":
            return Conflict
        return AbstractBVector._pattern_char(pc, vc)

    @classmethod
    def _char_pattern(cls, v, p):
        if v is None:
            return "x"
        if v is Conflict:
            return "?"
        return AbstractBVector._char_pattern(v, p)
    
    def __eq__(self, other):
        if not isinstance(other, BDelta):
            return NotImplemented
        return (self.false, self.true) == (other.false, other.true)

    def __le__(self, other):
        if not isinstance(other, BDelta):
            return NotImplemented
        return self in other

    def __contains__(self, other):
        if isinstance(other, type(self)):
            return (other.true & self.true, other.false & self.false) == (other.true, other.false)
        if isinstance(other, AbstractBVector):
            return str(other) in str(self)
        return False

    def __str__(self):
        return "".join(map(lambda x: self._ELT_TO_CHAR[x], reversed(self)))

    def __repr__(self):
        return f"{type(self).__name__}({self.size}, {self.false!r}, {self.true!r})"

    def __int__(self):
        return int(self.true & ~self.false)

    def __getitem__(self, index):
        if isinstance(index, int):
            t, f = self.true[index], self.false[index]
            if t:
                return Conflict if f else True
            else:
                return False if f else None
        else:
            m = self.make[index]
            v = self.value[index]
            c = self.conflict[index]
            return type(self)(len(m), v, m, c)

    def __iter__(self):
        for i in range(self.size):
            yield self[i]

    def __reversed__(self):
        for i in range(self.size, 0, -1):
            yield self[i - 1]

    def __invert__(self):
        return type(self)(self.size, self.true, self.false)

    def __len__(self):
        return self.unchanged.count(False)

    def __and__(self, other):
        other = self.make(other, self.size)
        return type(self)(self.size,
                          self.false & other.false,
                          self.true & other.true)

    def __or__(self, other):
        other = self.make(other, self.size)
        return type(self)(self.size,
                          self.false | other.false,
                          self.true | other.true)

    def __xor__(self, other):
        other = self.make(other, self.size)
        return type(self)(self.size,
                          self.false ^ other.false,
                          self.true ^ other.true)

    def __lshift__(self, shift):
        return type(self)(self.size,
                          self.false << shift,
                          self.truie << shift)

    def __rshift__(self, shift):
        return type(self)(self.size,
                          self.false >> shift,
                          self.true >> shift)

    def __mod__(self, n):
        if n is None or n == self.size:
            return self
        return type(self)(n, self.false % n, self.true % n)

    def __add__(self, other):
        return type(self)(self.size + other.size,
                          self.false + other.false,
                          self.true + other.true)

    def __sub__(self, other):
        other = self.make(other, self.size)
        conflict = self.unchanged & other.mask
        return type(self)(self.size,
                          self.false & (~other.false | other.conflict),
                          self.true & (~other.true | other.conflict))

    def __matmul__(self, other):
        other = self.make(other, self.size)
        return type(self)(self.size,
                          self.false | (other.false & self.unchanged),
                          self.true | (other.true & self.unchanged))

    def __call__(self, other):
        if self.conflict:
            raise Conflict(self.conflict)
        other = BVector.make(other, self.size)
        return (other | self.true) & ~self.false

    def count(self, value):
        match value:
            case x if x is Conflict:
                return self.conflict.count(True)
            case None:
                return self.unchanged.count(True)
            case True:
                return (self.true & ~self.false).count(True)
            case False:
                return (self.false & ~self.true).count(True)
            case _:
                return 0

class MutableBDelta(BDelta, MutableBitInterface):

    _BVECTOR_CLASS = MutableBVector

    def __setitem__(self, index, value):
        self.true[index] = bool(value)
        self.false[index] = value is False or value is Conflict
        return self
        
    def __delitem__(self, index):
        self[index] = None
        return self

    def insert(self, index, v):
        self.true.insert(index, bool(v))
        self.false.insert(index, v is False or v is Conflict)
        return self

    def __iand__(self, other):
        other = self.make(other, self.size)
        self.false &= other.false
        self.true &= other.true
        return self

    def __ior__(self, other):
        other = self.make(other, self.size)
        self.false |= other.false
        self.true |= other.true
        return self

    def __ixor__(self, other):
        other = self.make(other, self.size)
        self.false ^= other.false
        self.true ^= other.true
        return self

    def __ilshift__(self, shift):
        self.false <<= shift
        self.true <<= shift
        return self

    def __irshift__(self, shift):
        self.false >>= shift
        self.true >>= shift
        return self

    def __imod__(self, n):
        if n is None or n == self.size:
            return self
        self.false %= n
        self.true %= n
        return self

    def __iadd__(self, other):
        self.false += other.false
        self.true += other.true
        return self

    def __isub__(self, other):
        other = self.make(other, self.size)
        self.false &= (~other.false | other.conflict)
        self.true &= (~other.true | other.conflict)
        return self

    def __imatmul__(self, other):
        other = self.make(other, self.size)
        mask = self.unchanged
        self.false |= (other.false & mask)
        self.true |= (other.true & mask)
        return self
