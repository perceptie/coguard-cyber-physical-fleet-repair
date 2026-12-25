"""Indexed version of the v1 logical dispatch scan for large plants.

A blocked admission watches one conflicting reservation or unstarted predecessor.
A released blocker wakes its waiters. The frontier retains frozen scan order,
including deferral to the next event when a woken task's turn has passed.
"""
from collections import defaultdict
from heapq import heapify, heappop, heappush

from coguard.instances import EPS
from coguard.simulator import Floor


class IndexedFloor(Floor):
    def _resource_cache(self):
        super()._resource_cache()
        self.unseen = set(self.pending)
        self.blocked = defaultdict(list)

    def dispatch(self):
        held = self.selected | self.participant
        occupied = {r for i in self.active for r in self.resources[i]}
        staged = {r for i in self.reserved for r in self.resources[i]}
        def rank(i):
            return (bool(held and not held.isdisjoint(self.resources[i])),self.plan[i].priority,i)
        queue = [rank(i) for i in self.unseen | self.reserved]
        heapify(queue)
        self.unseen.clear()
        while queue:
            key = heappop(queue)
            i = key[-1]
            row, task, edge = self.plan[i], self.p.tasks[i], self.resources[i]
            if i not in self.reserved:
                blocker = next((r for r in edge if r in staged),None)
                if blocker is None:
                    blocker = next((~j for j in task.pred if self.starts[j] is None),None)
                if blocker is not None:
                    self.blocked[blocker].append(i)
                    continue
                staged.update(edge)
                self.reserved.add(i)
                self.emit("DISPATCH",task=i,team=row.team,epoch=self.epoch)
            for r in row.team:
                if (r not in occupied and self.legs[r] is None and self.pos[r]!=task.station
                        and self.outage[r]<=self.now+EPS):
                    end=self.now+self.p.travel(r,self.pos[r],task.station)
                    self.emit("DEPART",robot=r,origin=self.pos[r],dest=task.station,task=i)
                    self.legs[r]=(task.station,end)
                    self.push(end,"arrive",(r,task.station))
            if (not occupied.isdisjoint(edge) or not held.isdisjoint(edge)
                    or any(self.finishes[j] is None for j in task.pred)
                    or any(self.legs[r] or self.outage[r]>self.now+EPS for r in row.team)):
                continue
            self.reserved.remove(i)
            staged.difference_update(edge)
            occupied.update(edge)
            self.pending.remove(i)
            self.active.add(i)
            self.starts[i]=self.now
            self.emit("START",task=i,team=row.team,station=task.station,epoch=self.epoch)
            self.push(self.now+self.durations[i],"finish",i)
            for blocker in (*edge,~i):
                for j in self.blocked.pop(blocker,()):
                    woken=rank(j)
                    if woken>key:
                        heappush(queue,woken)
                    else:
                        self.unseen.add(j)

