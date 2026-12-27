import functools
import json
import math
from tkinter import *
from tkinter import ttk
from tkinter import filedialog
import neuro

class LineSegment:

    def __init__(self, canvas, x1, y1, x2, y2, thickness):
        self.canvas = canvas
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.thickness = thickness
        self.id = canvas.create_line(x1, y1, x2, y2, width=thickness)

    @classmethod
    def horizontal(cls, canvas, x, y, len, thickness):
        return cls(canvas, x, y, x + len, y, thickness)

    @classmethod
    def vertical(cls, canvas, x, y, len, thickness):
        return cls(canvas, x, y, x, y + len, thickness)

    def clone(self, dx, dy):
        return type(self)(self.canvas, self.x1 + dx, self.y1 + dy,
                          self.x2 + dx, self.y2 + dy, self.thickness)

    def bind(self, event, callback):
        self.canvas.tag_bind(self.id, event, lambda evt: callback(self, evt))

    def configure(self, **attrs):
        self.canvas.itemconfigure(self.id, **attrs)

    def scale(self, factorh, factorv):
        self.canvas.scale(self.id, self.x1, self.y1, factorh, factorv)

class Indicator(Canvas):

    def __init__(self, master, seg_len, ratio, thickness=3):
        super().__init__(master)
        self.seg_len = seg_len
        self.ratio = ratio
        self.thickness = thickness
        height = int(seg_len * ratio)
        self["width"] = seg_len + 2 * thickness
        self["height"] = 2 * height + 3 * thickness
        alpha = math.atan(ratio)
        dx = math.cos(alpha) * thickness / 2
        dy = dx * ratio
        top = LineSegment.horizontal(self, thickness, thickness // 2,
                                          seg_len, thickness) 
        middle = top.clone(0, height + thickness)
        bottom = middle.clone(0, height + thickness)
        left_top = LineSegment.vertical(self, thickness // 2, thickness,
                                        height, thickness)
        right_top = left_top.clone(seg_len + thickness, 0)
        left_bottom = left_top.clone(0, height + thickness)
        right_bottom = left_bottom.clone(seg_len + thickness, 0)
        top_diag = LineSegment(self, int(thickness + dx),
                               int(thickness + height - dy),
                               int(thickness + seg_len - dx),
                               int(thickness + dy), thickness)
        bottom_diag = top_diag.clone(0, height + thickness)
        self.segments = dict.fromkeys([top, middle, bottom,
                                       left_top, right_top,
                                       left_bottom, right_bottom,
                                       top_diag, bottom_diag], False)
        for seg in self.segments:
            seg.bind("<ButtonPress>", self._switch_state)

    def _switch_state(self, seg, _evt):
        self.segments[seg] = not self.segments[seg]
        seg.configure(fill="black" if not self.segments[seg] else "lightgreen")

class NeuronLinkInfo(Toplevel):

    def __init__(self, master, link):
        super().__init__(master)
        self.link = link
        self.frame = ttk.Frame(self)
        self.frame.pack()
        l = ttk.Label(self.frame, text=f"{link.w:.3f}")
        l.grid(row=0, column=0)
        l = ttk.Label(self.frame, text=f"{link.target.delta:.3f}")
        l.grid(row=1, column=0)

class NeuroRep:

    def __init__(self, base):
        self.base = base

class NeuroNodeRep(NeuroRep):

    def __init__(self, base, x, y):
        super().__init__(base)
        self.x = x
        self.y = y

class NeuroLinkRep(LineSegment, NeuroRep):

    def __init__(self, base, canvas, source, target):
        NeuroRep.__init__(self, base)
        LineSegment.__init__(self, canvas, x1=source.x, y1=source.y,
                             x2=target.x, y2=target.y, thickness=1)
        self.source = source
        self.target = target
        p = abs(target.x - source.x) / NeuroMeshRep.X_STEP / 10
        self.label_id = canvas.create_text(source.x + p * (target.x - source.x),
                                           source.y + p * (target.y - source.y),
                                           font="TkTooltipFont",
                                           text=f"{base.w:.3f}")
        self.update_state()

    def update_state(self):
        self.canvas.itemconfigure(self.label_id, text=f"{self.base.w:.3f}")
        if not self.base.ready:
            self.configure(fill="gray")
        elif not self.base.state:
            self.configure(fill="black")
        elif self.base.w > 0:
            self.configure(fill="lightgreen")
        else:
            self.configure(fill="red")

class NeuroOutputRep(LineSegment, NeuroRep):

    THICKNESS = 8

    def __init__(self, base, canvas, x, y):
        NeuroRep.__init__(self, base)
        LineSegment.__init__(self, canvas, x1=x, y1=y,
                             x2=x+1, y2=y+self.THICKNESS,
                             thickness=self.THICKNESS)
        self.update_state()
        self.bind("<ButtonPress>", type(self).toggle_expected)

    def toggle_expected(self, _evt):
        self.base.expected = not self.base.expected
        self.update_state()
    
    def update_state(self):
        if not self.base.ready:
            self.configure(fill="gray")
        elif not self.base.state:
            self.configure(fill="black"
                           if self.base.expected == self.base.state
                           else "yellow")
        else:
            self.configure(fill="lightgreen"
                           if self.base.expected == self.base.state
                           else "red")

class NeuroThresholdRep(LineSegment, NeuroRep):

    THICKNESS = 10

    def __init__(self, base, canvas, x, y):
        NeuroRep.__init__(self, base)
        LineSegment.__init__(self, canvas, x1=x, y1=y,
                             x2=x, y2=y+2,
                             thickness=1)
        self.update_state()
        
    def update_state(self):
        self.configure(width=abs(self.base.w) * self.THICKNESS)
        if self.base.w < 0.0:
            self.configure(fill="red")
        else:
            self.configure(fill="lightgreen")

class NeuroMeshRep(Canvas, NeuroRep):

    X_ORIGIN = 5
    Y_ORIGIN = 5
    X_STEP = 150
    Y_STEP = 300

    def __init__(self, master, base):
        Canvas.__init__(self, master)
        NeuroRep.__init__(self, base)
        self.link_rep = {}
        self.neuro_rep = set()
        self.out_rep = set()
        self.threshold_rep = set()

    def add(self, lrep):
        self.link_rep[lrep.base] = lrep
        lrep.bind("<ButtonPress>", self._show_info)
        self.neuro_rep.add(lrep.source)
        self.neuro_rep.add(lrep.target)

    def add_out(self, rep):
        self.out_rep.add(rep)

    def add_threshold(self, rep):
        self.threshold_rep.add(rep)

    def resize(self):
        self["width"] = max(n.x for n in self.neuro_rep) + self.X_ORIGIN
        self["height"] = max(n.y for n in self.neuro_rep) + 10 + self.Y_ORIGIN

    def _show_info(self, seg, _evt):
        info = NeuronLinkInfo(self, seg.base)
    
    def update_state(self):
        for lrep in self.link_rep.values():
            lrep.update_state()
        for orep in self.out_rep:
            orep.update_state()
        for trep in self.threshold_rep:
            trep.update_state()


class NeuroMeshRepresent(neuro.NeuroMeshMap):

    def __init__(self, master, mesh):
        super().__init__()
        self.meshrep = NeuroMeshRep(master, mesh)

    def map_node(self, n):
        return NeuroNodeRep(n,
                         n.metadata["index"] * self.meshrep.X_STEP +
                         self.meshrep.X_ORIGIN,
                         n.metadata["layer"] * self.meshrep.Y_STEP +
                         self.meshrep.Y_ORIGIN)

    def map_link(self, l):
        if isinstance(l, neuro.InnerLink) and l.w:
            rep = NeuroLinkRep(l, self.meshrep, self[l.source], self[l.target])
            self.meshrep.add(rep)
        if isinstance(l, neuro.Output):
            rep = NeuroOutputRep(l, self.meshrep,
                                 l.source.metadata["index"] * self.meshrep.X_STEP +
                                 self.meshrep.X_ORIGIN,
                                 l.source.metadata["layer"] * self.meshrep.Y_STEP +
                                 self.meshrep.Y_ORIGIN + 10)
            self.meshrep.add_out(rep)
        if isinstance(l, neuro.Threshold):
            rep = NeuroThresholdRep(l, self.meshrep,
                                 l.target.metadata["index"] * self.meshrep.X_STEP +
                                 self.meshrep.X_ORIGIN + self.meshrep.X_STEP / 2,
                                 l.target.metadata["layer"] * self.meshrep.Y_STEP +
                                 self.meshrep.Y_ORIGIN + 10)
            self.meshrep.add_threshold(rep)

class NeuroMeshGenerate(Toplevel):

    def __init__(self, master):
        super().__init__(master)
        self.frame = ttk.Frame(self)
        self.frame.pack()
        self.layersvar = IntVar(value=1)
        self.outputvar = IntVar(value=1)
        self.scalevar = DoubleVar(value=0.0)
        ttk.Label(self.frame, text="Layers").grid(column=0, row=0)
        ttk.Label(self.frame, text="Outputs").grid(column=0, row=1)
        ttk.Label(self.frame, text="Scale").grid(column=0, row=2)
        ttk.Spinbox(self.frame, textvariable=self.layersvar, from_=1, to=10).grid(column=1, row=0)
        ttk.Spinbox(self.frame, textvariable=self.outputvar, from_=1, to=100).grid(column=1, row=1)
        ttk.Scale(self.frame, variable=self.scalevar, from_=0.0, to=1.0).grid(column=1, row=2)
        ttk.Label(self.frame, textvariable=self.layersvar).grid(column=2, row=0)
        ttk.Label(self.frame, textvariable=self.outputvar).grid(column=2, row=1)
        ttk.Label(self.frame, textvariable=self.scalevar).grid(column=2, row=2)
        ttk.Button(self.frame, text="Cancel", command=self.destroy).grid(column=0, row=3)
        ttk.Button(self.frame, text="Ok", command=self.generate).grid(column=1, row=3)

    def generate(self):
        self.master.set_mesh(neuro.NeuroMesh.make_random_grid(self.layersvar.get(),
                                                              self.outputvar.get(), 9,
                                                              self.scalevar.get()))
        self.destroy()

class App(Tk):

    def __init__(self):
        super().__init__()
        self.frm = ttk.Frame(self, padding=10)
        self.frm.grid()

        self.indicator = Indicator(self.frm, 50, 1.5, 5)
        self.indicator.grid(column=0, row=0)
        self.mesh = neuro.NeuroMesh.make_random_grid(3, 10, 9)
        self._make_rep()
        self.rate = DoubleVar()
        ttk.Button(self.frm, text="Quit", command=self.destroy).grid(column=0, row=1)
        ttk.Button(self.frm, text="Run", command=self.classify).grid(column=1, row=1)
        ttk.Button(self.frm, text="Store", command=self.remember).grid(column=1, row=2)
        ttk.Scale(self.frm, variable=self.rate, from_=0.0, to=1.0).grid(column=2, row=1)
        ttk.Button(self.frm, text="Train", command=self.train).grid(column=3, row=1)
        self.trainloop = ttk.Button(self.frm, text="Train Loop", command=self.train_loop)
        self.trainloop.grid(column=4, row=1)
        self.gainvar = DoubleVar()
        ttk.Label(self.frm, textvariable=self.gainvar).grid(column=3, row=2)
        self.itervar = IntVar()
        ttk.Label(self.frm, textvariable=self.itervar).grid(column=4, row=2)
        ttk.Button(self.frm, text="Load", command=self.load_weights).grid(column=5, row=1)
        ttk.Button(self.frm, text="Generate", command=self.generate).grid(column=6, row=1)
        self.samples = []

    def _make_rep(self):
        transformer = NeuroMeshRepresent(self.frm, self.mesh)
        transformer(self.mesh)
        self.meshrep = transformer.meshrep
        self.meshrep.resize()
        self.meshrep.grid(column=1, row=0)

    def set_mesh(self, mesh):
        self.mesh = mesh
        self.meshrep.grid_forget()
        self._make_rep()

    def classify(self):
        self.mesh.reset()
        for inp, v in zip(self.mesh.inputs,
                          self.indicator.segments.values(), strict=True):
            inp.value = v
        assert self.mesh.ready
        self.mesh()
        self.meshrep.update_state()

    def forward(self, sample):
        self.mesh.reset()
        for inp, v in sample[0]:
            inp.value = v
        for out, exp in sample[1]:
            out.expected = exp
        assert self.mesh.ready
        self.mesh()
        self.meshrep.update_state()

    def remember(self):
        self.samples.append(([ (inp, inp.value) for inp in self.mesh.inputs ],
                             [ (out, out.expected) for out in self.mesh.outputs ]))

    def load_weights(self):
        f = filedialog.askopenfile(filetypes=[("JSON files", "*.json")])
        if f is None:
            return
        with f:
            j = json.load(f)
        self.mesh = neuro.NeuroMesh.from_json(j)

    def train(self):
        self.gainvar.set(self.mesh.train(self.rate.get()))
        self.meshrep.update_state()
        return self.gainvar.get() > 0.0

    def train_loop(self):
        self.trainloop.tk_busy_hold()
        self.itervar.set(0)
        while not self.mesh.trained:
            for s in self.samples:
                self.forward(s)
                if not self.train():
                    self.trainloop.tk_busy_forget()
                    return
            self.itervar.set(self.itervar.get() + 1)
        self.trainloop.tk_busy_forget()

    def generate(self):
        NeuroMeshGenerate(self)        

app = App()
app.mainloop()
