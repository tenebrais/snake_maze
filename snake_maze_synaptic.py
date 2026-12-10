"""Integrated Level III navigation with the existing compliant or ideal plant."""
from snake_maze_v5a import ContactSimulation
from snake_maze_v4 import ContinuousSimulation
from synaptic_navigation import SynapticNavigation

class SynapticMixin:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.net=SynapticNavigation(self.maze.xy,self.net.dt);self.mem=self.net
    def summary(self):
        s=super().summary();s.update(memory_model='three-factor synaptic corridor memory',eligibility_states=self.net.e.size,plastic_synapses=self.net.e.size,action_neurons=5,action_spikes=len(self.net.action_spikes),delay_relays=0,transaction_sequencer='timed event windows',pending_tags=int((self.net.e>.5).sum()))
        return s

class SynapticContactSimulation(SynapticMixin,ContactSimulation):pass
class SynapticIdealSimulation(SynapticMixin,ContinuousSimulation):pass
