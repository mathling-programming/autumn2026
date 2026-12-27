import functools
import random
import bvector
import graphviz

class JsonRep:

    def to_json(self):
        raise NotImplementedError

    _TYPES = {}
    def __init_subclass__(cls, /, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._TYPES[cls.__name__] = cls

    @classmethod
    def from_json(cls, /, type, **kwargs):
        dyn_cls = cls._TYPES[type]
        args = dyn_cls._convert_json_args(**kwargs)
        return dyn_cls(**args)

    @classmethod
    def _convert_json_args(cls, **kwargs):
        return {}

    @property
    def json_id(self):
        return str(id(self))

class Link(JsonRep):

    UNSET = NotImplemented

    def __init__(self):
        self.state = self.UNSET

    @property
    def ready(self):
        return self.state is not self.UNSET

    def reset(self):
        self.state = self.UNSET

    @property
    def neurons(self):
        return set()

    def add(self):
        pass

    def to_json(self):
        return {"type": type(self).__name__ }

    _TYPES = {}

    def to_gv(self, graph, nodemap):
        pass
    
    def back_propagate(self):
        pass
    
class InboundLink(Link):

    def __init__(self, w, target):
        Link.__init__(self)
        self.w = w
        self.target = target

    @property
    def neurons(self):
        return super().neurons | {self.target}

    @property
    def value(self):
        return self.w if self.state else 0.0

    def add(self):
        super().add()
        self.target.add_input(self)

    def update_weight(self, dw):
        self.w += dw
        return abs(dw)

    def to_json(self):
        return super().to_json() | {"w": self.w,
                                  "target": self.target.json_id}

    @classmethod
    def _convert_json_args(cls, nodes, w, target, **kwargs):
        return super()._convert_json_args(nodes=nodes, **kwargs) | {"w": w, "target": nodes[target]}

class OutboundLink(Link):

    def __init__(self, source):
        Link.__init__(self)
        self.source = source

    @property
    def neurons(self):
        return super().neurons | {self.source}

    def add(self):
        super().add()
        self.source.add_output(self)

    def to_json(self):
        return super().to_json() | {"source": self.source.json_id}

    @classmethod
    def _convert_json_args(cls, nodes, source, **kwargs):
        return super()._convert_json_args(nodes=nodes, **kwargs) | {"source": nodes[source]}

class Threshold(InboundLink):

    def __init__(self, w, target):
        super().__init__(w, target)
        self.state = True

    def reset(self):
        pass

    def clone(self, new_tgt):
        return type(self)(self.w, new_tgt)

    def to_gv(self, graph, nodemap):
        graph.node(nodemap[self.target], f"{self.w:.3f}")

class Output(OutboundLink):

    def __init__(self, source):
        super().__init__(source)
        self.expected = False

    def clone(self, new_src):
        return type(self)(new_src)

    def back_propagate(self):
        self.source.update_delta(int(self.expected))

class InnerLink(InboundLink, OutboundLink):

    def __init__(self, w, source, target):
        InboundLink.__init__(self, w, target)
        OutboundLink.__init__(self, source)

    def clone(self, new_src, new_tgt):
        return type(self)(self.w, new_src, new_tgt)

    def to_gv(self, graph, nodemap):
        graph.edge(nodemap[self.source], nodemap[self.target],
                   label=f"{self.w:.3f}")

    def back_propagate(self):
        self.source.adjust_delta(self.w * self.target.delta)

class NeuroMeshNode(JsonRep):

    def __init__(self, **metadata):
        self.metadata = metadata
        self.outputs = set()

    def copy(self):
        return type(self)(**self.metadata)

    def add_output(self, link: OutboundLink):
        assert isinstance(link, OutboundLink)
        assert link.source is self
        self.outputs.add(link)

    @property
    def ready(self):
        raise NotImplementedError

    @property
    def output(self):
        raise NotImplementedError

    def reset(self):
        pass

    def __call__(self):
        v = self.output
        for l in self.outputs:
            l.state = v

    def to_json(self):
        return {"type": type(self).__name__, **self.metadata}

    @classmethod
    def _convert_json_args(cls, **kwargs):
        return kwargs

    _TYPES = {}

    def to_gv(self, graph, nodemap):
        graph.node(self.gv_id, label="")

    @property
    def gv_id(self):
        return "n" + self.json_id

    def update_weights(self, rate):
        return 0.0

    def update_delta(self, expected):
        pass

    def adjust_delta(self, incr):
        pass

class Input(NeuroMeshNode):

    def __init__(self, **metadata):
        super().__init__(**metadata)
        self.value = Link.UNSET

    @property
    def ready(self):
        return self.value is not Link.UNSET

    @property
    def output(self):
        return self.value

    def reset(self):
        self.value = Link.UNSET

class Neuron(NeuroMeshNode):

    def __init__(self, **metadata):
        super().__init__(**metadata)
        self.inputs = set()
        self.delta = 0.0

    def add_input(self, link: InboundLink):
        assert isinstance(link, InboundLink)
        assert link.target is self
        self.inputs.add(link)

    @property
    def ready(self):
        return all(l.ready for l in self.inputs)

    @property
    def weighted_sum(self):
        return sum(l.value for l in self.inputs)

    @property
    def output(self):
        return self.activate(self.weighted_sum)

    def activate(self, s):
        return s >= 0

    def gradient(self, v):
        return 1

    def update_delta(self, expected):
        actual = self.output
        err = expected - actual
        self.delta = err * self.gradient(actual)
        for l in self.inputs:
            l.back_propagate()

    def adjust_delta(self, incr):
        self.delta += incr * self.gradient(self.output)
        for l in self.inputs:
            l.back_propagate()

    def update_weights(self, rate):
        delta = 0.0
        for l in self.inputs:
            delta += l.update_weight(rate * self.delta * int(l.state))
        return delta

    def reset(self):
        self.delta = 0.0

class NeuroMesh:

    def __init__(self):
        self.links = set()
        self.neurons = set()

    def add(self, link):
        if link in self.links:
            return self
        self.neurons |= link.neurons
        link.add()
        self.links.add(link)
        return self

    @property
    def ready(self):
        return all(n.ready for n in self.inputs)

    @property
    def complete(self):
        return all(l.ready for l in self.links if isinstance(l, Output))

    def step(self):
        for n in self.neurons:
            if n.ready:
                n()
        return self

    def __call__(self):
        while not self.complete:
            self.step()
        return self

    def reset(self):
        for n in self.neurons:
            n.reset()
        for l in self.links:
            l.reset()

    def train(self, rate):
        for l in self.outputs:
            l.back_propagate()
        delta = 0.0
        for n in self.neurons:
            delta += n.update_weights(rate)
        return delta

    @classmethod
    def make_random_grid(cls, n_layers, n_output, n_input, scale=1.0):
        mesh = cls()
        inputs = [ Input(index=i, layer=0) for i in range(n_input) ]
        grid = [[ Neuron(layer=i + 1, index=j) for j in range(n_output)]
                for i in range(n_layers)]
        for n1 in grid[0]:
            for inp in inputs:
                mesh.add(InnerLink(random.uniform(-1.0 * scale, 1.0 * scale), inp, n1))
            mesh.add(Threshold(random.uniform(-n_input * scale, n_input * scale), n1))
        for l in range(1, n_layers):
            for n1 in grid[l]:
                for n0 in grid[l - 1]:
                    mesh.add(InnerLink(random.uniform(-1.0 * scale, 1.0 * scale), n0, n1))
            mesh.add(Threshold(random.uniform(-n_output * scale, n_output * scale), n1))
        for n in grid[n_layers - 1]:
            mesh.add(Output(n))
        return mesh

    @classmethod
    def make_from_samples(cls, input_size, p, samples):
        mesh = cls()
        inputs = [ Input(index=i, layer=0) for i in range(input_size) ]
        total_samples = sum(len(s) for s in samples.values())
        sensors = [ Neuron(index=i, layer=1) for i in range(total_samples) ]
        groups = [ Neuron(index=i, layer=2) for i in range(len(samples)) ]
        minvals = [ 0 ] * total_samples
        maxvals = [ 0 ] * total_samples
        for i in range(input_size):
            n1 = sum(1 for c in samples.values() for x in c if x[i])
            n0 = total_samples - n1
            p1 = 1 / n1
            p0 = 1 / n0
            for j, sample in enumerate(x for c in samples.values() for x in c):
                w = p1 if sample[i] else -p0
                if w < 0:
                    minvals[j] += w
                else:
                    maxvals[j] += w
                mesh.add(InnerLink(w, inputs[i], sensors[j]))

        for i in range(total_samples):
            mesh.add(Threshold(-(p * (maxvals[i] - minvals[i]) + minvals[i]),
                               sensors[i]))

        j = 0
        for i, c in enumerate(samples.values()):
            for k in range(j, j + len(c)):
                mesh.add(InnerLink(1.0, sensors[k], groups[i]))
            mesh.add(Threshold(-0.5, groups[i]))
            j += len(c)
            mesh.add(Output(groups[i]))
        return mesh

    @property
    def inputs(self):
        return filter(lambda x: isinstance(x, Input), self.neurons)

    @property
    def outputs(self):
        return filter(lambda x: isinstance(x, Output), self.links)

    @property
    def trained(self):
        return all(x.state == x.expected for x in self.outputs)

    def to_json(self):
        m = NeuroMeshToJson()
        m(self)
        return m.to_json()

    def to_gv(self):
        m = NeuroMeshToGv()
        m(self)
        return m.graph

    @classmethod
    def from_json(cls, rep):
        mesh = cls()
        nodes = { name: NeuroMeshNode.from_json(**v) for name, v in rep["nodes"].items() }
        for l in rep["links"]:
            mesh.add(Link.from_json(nodes=nodes, **l))
        return mesh

class NeuroMeshMap:

    def __init__(self):
        self.nodemap = {}

    def __getitem__(self, n):
        return self.nodemap[n]

    def map_node(self, n):
        raise NotImplementedError

    def map_link(self, l):
        raise NotImplementedError

    def __call__(self, mesh):
        for n in mesh.neurons:
            n0 = self.map_node(n)
            self.nodemap[n] = n0
        for l in mesh.links:
            self.map_link(l)

class NeuroMeshCopy(NeuroMeshMap):

    def __init__(self):
        super().__init__()
        self.mesh = NeuroMesh()

    def map_node(self, n):
        return n.copy()

    @functools.singledispatchmethod
    def clone_link(self, l):
        assert False

    @clone_link.register
    def _(self, l: Threshold):
        return l.clone(self[l.target])

    @clone_link.register
    def _(self, l: Output):
        return l.clone(self[l.source])

    @clone_link.register
    def _(self, l: InnerLink):
        return l.clone(self[l.source], self[l.target])

    def map_link(self, l):
        self.mesh.add(self.clone_link(l))

class NeuroMeshToJson(NeuroMeshMap):

    def __init__(self):
        super().__init__()
        self.links = []

    def map_node(self, n):
        return n.to_json()

    def map_link(self, l):
        self.links.append(l.to_json())

    def to_json(self):
        return {"nodes": { n.json_id: jrep for n, jrep in self.nodemap.items() },
                "links": self.links}
        
class NeuroMeshToGv(NeuroMeshMap):

    def __init__(self):
        super().__init__()
        self.graph = graphviz.Digraph()

    def map_node(self, n):
        n.to_gv(self.graph, self)
        return n.gv_id

    def map_link(self, l):
        l.to_gv(self.graph, self)
