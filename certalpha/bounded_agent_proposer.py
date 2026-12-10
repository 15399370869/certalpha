"""Line-delimited local agent interface. No network and no generated code execution."""
import json

class AgentProposer:
    def __init__(self, reader, writer):
        self.reader,self.writer=reader,writer
        self.history=[];self.plan=None
    def record(self,kind,row):
        if kind=='decision':
            self.history.append({k:v for k,v in row.items() if k in
                ('trial','parent','window','status','reason','incumbent','parent_net_delta','root_net_delta','child_ic','n_pairs')})
    def __call__(self,policy,incumbent,seen):
        request=dict(kind='request_proposal',parent=incumbent,remaining_windows=sorted(set(policy.windows)-seen),
            observations=self.history,required=['parent','window','hypothesis','falsifier'])
        self.writer.write(json.dumps(request,allow_nan=False)+'\n');self.writer.flush()
        line=self.reader.readline(8193)
        if len(line)>8192 or not line.endswith('\n'):raise ValueError('missing or oversized agent response')
        obj=json.loads(line)
        if not isinstance(obj,dict) or set(obj)!=set(request['required']):raise ValueError('invalid proposal schema')
        if (type(obj['parent']) is not int or obj['parent']!=incumbent or type(obj['window']) is not int
            or obj['window'] not in request['remaining_windows']):raise ValueError('wrong parent or window')
        if any(not isinstance(obj[k],str) or not obj[k].strip() or len(obj[k])>600 for k in ('hypothesis','falsifier')):
            raise ValueError('missing or oversized research rationale')
        self.plan=obj
        return obj['window']
