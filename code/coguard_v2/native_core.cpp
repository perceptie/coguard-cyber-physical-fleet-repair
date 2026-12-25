// Single-threaded recurrences on contiguous NumPy arrays, no fast-math.
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <vector>

extern "C" int forecast_kernel(int n, int nr, int ns, int width,
    const int *sites, const double *nom, const double *dist, const double *speed,
    const int *pre, const int *parents, const int *succ, const int *children,
    const int *priority, const int *teams, const unsigned char *pending,
    const double *available, const int *origin, const double *busy0, double *ends) {
    std::vector<double> free(available, available+nr), busy(busy0, busy0+ns);
    std::vector<int> pos(origin, origin+nr), degree(n,0);
    std::array<std::deque<int>,16> queues;
    int mask=0, count=0;
    auto insert = [&](int i) {
        queues[priority[i]].push_back(i);
        mask |= 1<<priority[i];
    };
    for (int i=0; i<n; ++i) if (pending[i]) {
        for (int j=pre[i]; j<pre[i+1]; ++j) degree[i] += pending[parents[j]];
        if (!degree[i]) insert(i);
    }
    while (mask) {
        const int k=__builtin_ctz(mask), i=queues[k].front(), st=sites[i];
        queues[k].pop_front();
        if (queues[k].empty()) mask &= ~(1<<k);
        double start=busy[st];
        for (int j=pre[i]; j<pre[i+1]; ++j) start=std::max(start,ends[parents[j]]);
        for (int j=0; j<width; ++j) {
            int r=teams[i*width+j];
            if (r>=0) start=std::max(start,free[r]+dist[pos[r]*ns+st]/speed[r]);
        }
        const double end=start+nom[i];
        busy[st]=ends[i]=end;
        for (int j=0; j<width; ++j) {
            int r=teams[i*width+j];
            if (r>=0) {free[r]=end; pos[r]=st;}
        }
        for (int j=succ[i]; j<succ[i+1]; ++j) {
            const int b=children[j];
            if (--degree[b]==0) insert(b);
        }
        ++count;
    }
    return count;
}

extern "C" void decode_kernel(int norder, int nr, int ns, int width,
    const int *order, const int *site, const int *req, const int *role,
    const double *nom, const double *available, const int *origin, const double *busy0,
    const double *distance, const double *inverse_speed, const float *logits,
    const float *scale, const float *noise, double temperature, int *result) {
    std::vector<double> free(available,available+nr), busy(busy0,busy0+ns);
    std::vector<int> pos(origin,origin+nr);
    std::vector<double> arrival(nr), score(nr);
    for (int rank=0; rank<norder; ++rank) {
        int i=order[rank], s=site[i];
        for (int r=0; r<nr; ++r) {
            double travel=distance[pos[r]*ns+s]*inverse_speed[r];
            arrival[r]=free[r]+travel;
            score[r]=logits[i*nr+r]-scale[0]*std::max(0.,arrival[r]-busy[s])-scale[1]*travel;
        }
        double start=busy[s];
        for (int j=0; j<width && req[i*width+j]>=0; ++j) {
            int best=-1;
            double value=-INFINITY;
            for (int r=0; r<nr; ++r) if (role[r]==req[i*width+j]) {
                double v=score[r]+(noise?temperature*noise[(rank*width+j)*nr+r]:0.);
                if (v>value) {best=r; value=v;}
            }
            result[i*width+j]=best;
            if (best<0) return;
            score[best]=-INFINITY;
            start=std::max(start,arrival[best]);
        }
        busy[s]=start+nom[i];
        for (int j=0; j<width && req[i*width+j]>=0; ++j) {
            int r=result[i*width+j];
            free[r]=busy[s]; pos[r]=s;
        }
    }
}

/* Five independent candidate calendars. NumPy supplies all random draws and
 * priority order. The loop preserves the frozen decoder's float32 station
 * writeback, float64 robot calendars, legal-role masks and first-argmax ties. */
#include <math.h>
#include <stdint.h>

extern "C" void decode_batch(int batches, int pending, int robots, int stations, int width,
                  int tasks, const int32_t *order, const int32_t *sites,
                  const int32_t *role, const int32_t *req, const float *logits,
                  const float *scale, const double *travel, const double *nominal,
                  const double *noise, double *free_at, int32_t *pos,
                  float *station_at, int32_t *chosen) {
    std::vector<double> arrival(robots), scores(robots);
    for (int j = 0; j < pending; ++j) {
        for (int b = 0; b < batches; ++b) {
            int i = order[b * pending + j], s = sites[i];
            double *ready = free_at + b * robots;
            int32_t *location = pos + b * robots;
            float *busy = station_at + b * stations;
            for (int r = 0; r < robots; ++r) {
                double transit = travel[(r * stations + location[r]) * stations + s];
                arrival[r] = ready[r] + transit;
                double excess = fmax(0., arrival[r] - (double)busy[s]);
                scores[r] = logits[i * robots + r] - scale[0] * excess - scale[1] * transit;
            }
            int32_t *team = chosen + (b * tasks + i) * width;
            double start = busy[s];
            int size = 0;
            for (int slot = 0; slot < width && req[i * width + slot] >= 0; ++slot) {
                const double *z = noise ? noise + ((b * pending + j) * width + slot) * robots : nullptr;
                int winner = -1;
                double best = -INFINITY;
                for (int r = 0; r < robots; ++r) {
                    if (role[r] != req[i * width + slot]) continue;
                    int used = 0;
                    for (int h = 0; h < size; ++h) used |= (r == team[h]);
                    double val = scores[r] + (z ? z[r] : 0.);
                    if (!used && val > best) { winner = r; best = val; }
                }
                if (winner < 0) return;  /* Python validates every returned slot. */
                team[size++] = winner;
                start = fmax(start, arrival[winner]);
            }
            double end = start + nominal[i];
            busy[s] = (float)end;
            for (int h = 0; h < size; ++h) {
                ready[team[h]] = end;
                location[team[h]] = s;
            }
        }
    }
}


extern "C" void zone_bounds(int n, int ns, int width, const int *site,
    const int *pre, const int *parents, const int *team, const int *pos,
    const double *nom, const double *speed, const double *dist,
    const unsigned char *pending, const double *free, const double *busy,
    double now, double floor, double *ends, double *due, double *weight,
    double *lower, unsigned char *critical) {
    for (int child=n-1; child>=0; --child) if (pending[child]) {
        for (int a=pre[child]; a<pre[child+1]; ++a) {
            int parent=parents[a];
            due[parent]=std::min(due[parent],due[child]-nom[child]);
            weight[parent]=std::max(weight[parent],weight[child]);
        }
    }
    for (int i=0; i<n; ++i) if (pending[i]) {
        const int st=site[i];
        double at=busy[st];
        for (int j=0; j<width && team[i*width+j]>=0; ++j) {
            int r=team[i*width+j];
            at=std::max(at,free[r]+dist[pos[r]*ns+st]/speed[r]);
        }
        for (int a=pre[i]; a<pre[i+1]; ++a) {
            int parent=parents[a];
            at=std::max(at,ends[parent]);
            for (int j=0; j<width && team[i*width+j]>=0; ++j) {
                int r=team[i*width+j];
                for (int k=0; k<width; ++k) if (team[parent*width+k]==r)
                    at=std::max(at,ends[parent]+dist[site[parent]*ns+st]/speed[r]);
            }
            if (pending[parent] && weight[parent]>=10 && weight[i]>=10
                && due[parent]>=due[i]-nom[i]-1e-9) critical[parent]=critical[i]=1;
        }
        ends[i]=at+floor*nom[i];
        lower[i]=at-now;
    }
}

extern "C" int forecast_batch(int batches, int n, int nr, int ns, int width,
    const int *sites, const double *nom, const double *dist, const double *speed,
    const int *pre, const int *parents, const int *succ, const int *children,
    const int *priority, const int *teams, const unsigned char *pending,
    const double *available, const int *origin, const double *busy, double *ends) {
    int count = 0;
    for (int b=0; b<batches; ++b) {
        count=forecast_kernel(n,nr,ns,width,sites,nom,dist,speed,pre,parents,succ,children,
             priority+b*n,teams+b*n*width,pending,available,origin,busy,ends+b*n);
    }
    return count;
}

extern "C" void zone_pair_features(int nt, int nr, int ns, int width,
    const int *ids, const int *local_sites, const int *team, const int *index,
    const unsigned char *imminent, const float *prototype, float *out) {
    for (int i=0; i<nt; ++i) {
        const int global=ids[i], st=local_sites[i];
        float *row=out+i*nr*9;
        std::copy_n(prototype+st*nr*9,nr*9,row);
        if (imminent[global]) for (int r=0; r<nr; ++r) row[r*9+5]=1;
        for (int j=0; j<width; ++j) {
            int member=team[global*width+j];
            if (member<0) break;
            int local=index[member];
            if (local>=0) row[local*9+3]=1;
        }
    }
}

extern "C" void zone_task_columns(int n, int ns, const int *site, const int *zone,
    const unsigned char *pending, const double *nom, const double *due, const double *deadline,
    double now, double median, float *columns) {
    std::vector<double> work(ns,0.), horizon(ns,median);
    std::vector<std::vector<int>> groups(ns);
    for (int i=0; i<n; ++i) if (pending[i]) {
        work[site[i]]+=nom[i];
        groups[site[i]].push_back(i);
    }
    for (int st=0; st<ns; ++st) horizon[zone[st]]=std::max(horizon[zone[st]],work[st]);
    for (int i=0; i<n; ++i) {
        const double h=horizon[zone[site[i]]];
        columns[3*i]=std::clamp((deadline[i]-now-nom[i])/h,-2.,4.);
        columns[3*i+1]=std::clamp((due[i]-now-nom[i])/h,-2.,4.);
        columns[3*i+2]=0.;
    }
    for (auto &tasks:groups) if (tasks.size()>1) {
        std::stable_sort(tasks.begin(),tasks.end(),[&](int x,int y){return due[x]<due[y];});
        size_t start=0;
        for (size_t j=0;j<tasks.size();++j) {
            if (due[tasks[j]]!=due[tasks[start]]) start=j;
            columns[3*tasks[j]+2]=double(start)/(tasks.size()-1);
        }
    }
}

// Single gather index per task-robot pair. The two binary channels select
// one of four physical MLP inputs for each station and robot.
extern "C" void zone_pair_codes(int nt, int nr, int width, const int *ids,
    const int *sites, const int *team, const int *index, const unsigned char *imminent, int *out) {
    for (int i=0; i<nt; ++i) {
        const int global=ids[i], offset=(sites[i]*4+2*imminent[global])*nr;
        int *row=out+i*nr;
        for (int r=0; r<nr; ++r) row[r]=offset+r;
        for (int j=0; j<width; ++j) {
            int member=team[global*width+j];
            if (member<0) break;
            int local=index[member];
            if (local>=0) row[local]+=nr;
        }
    }
}

struct FocusedBurst {
    int n, nr, ns, width, pending;
    const int *order,*site,*role,*req;
    const float *logits,*scale;
    const double *travel,*nominal_scaled,*noise;
    double *decoder_free;
    int *decoder_pos;
    float *decoder_busy;
    const double *nom,*dist,*speed;
    const int *pre,*parents,*succ,*children,*priority;
    int *teams;
    const unsigned char *pending_mask;
    const double *free;
    const int *pos;
    const double *busy;
    double *ends;
};

extern "C" int focused_burst(FocusedBurst *x) {
    constexpr int neighbors=5, candidates=1+neighbors;
    // Row zero is the greedy incumbent. The five decoded buffers are consumed
    // directly by the scorer, including fixed rows copied from the public cut.
    decode_batch(neighbors,x->pending,x->nr,x->ns,x->width,x->n,
        x->order,x->site,x->role,x->req,x->logits,x->scale,x->travel,x->nominal_scaled,
        x->noise,x->decoder_free,x->decoder_pos,x->decoder_busy,x->teams+x->n*x->width);
    for (int b=0; b<candidates; ++b) {
        const int done=forecast_kernel(x->n,x->nr,x->ns,x->width,x->site,x->nom,
            x->dist,x->speed,x->pre,x->parents,x->succ,x->children,x->priority+b*x->n,
            x->teams+b*x->n*x->width,x->pending_mask,x->free,x->pos,x->busy,x->ends+b*x->n);
        if (done!=x->pending) return -1;
    }
    return 0;
}
