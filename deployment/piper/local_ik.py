"""Bounded numerical TCP IK and feedback-checked joint trajectories for Piper.

Modified-DH parameters are read from the installed official Piper SDK model.
No model weights or extra robotics packages are required.
"""
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from eef import error
from joint_filter import JointFilter


class IKTimeout(ValueError):pass


class Model:
    def __init__(self,offset):
        from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
        sdk=C_PiperForwardKinematics(dh_is_offset=offset)
        self.a=np.asarray(sdk._a)*.001;self.d=np.asarray(sdk._d)*.001
        self.alpha=np.asarray(sdk._alpha);self.theta=np.asarray(sdk._theta)
        self.offset=offset

    def fk(self,q,tool):
        t=np.eye(4)
        for a,d,alpha,theta in zip(self.a,self.d,self.alpha,self.theta+q):
            c,s=np.cos(theta),np.sin(theta);ca,sa=np.cos(alpha),np.sin(alpha)
            t=t@np.array([[c,-s,0,a],[s*ca,c*ca,-sa,-sa*d],[s*sa,c*sa,ca,ca*d],[0,0,0,1.]])
        return t[:3,3]+t[:3,:3]@tool,Rotation.from_matrix(t[:3,:3])


class LocalIK:
    def __init__(self,hardware,config,emit):
        self.hardware=hardware;self.config=config;self.emit=emit;self.profiles={};self.previous={}
        self.controllers=getattr(hardware,'controllers',{'right':hardware})
        self.mode_ready=False;self.target_count=0
        self.filters={};self.filter_enabled=config.get('joint_filter',True)

    def joints(self,h):
        msg=h.arm.GetArmJointMsgs()
        if msg.Hz<=0 or not 0<=time.time()-msg.time_stamp<=h.config['limits']['feedback_max_age_s']:
            raise RuntimeError(f'{h.side}: stale joint feedback in local IK')
        with h.mu:
            if any(time.monotonic()-h.rx.get(k,0)>h.config['limits']['feedback_max_age_s'] for k in (0x2a5,0x2a6,0x2a7)):
                raise RuntimeError(f'{h.side}: incomplete joint CAN feedback in local IK')
        return np.deg2rad([getattr(msg.joint_state,f'joint_{i}')*.001 for i in range(1,7)])

    def measured(self,h):
        msg=h.arm.GetArmEndPoseMsgs();e=msg.end_pose
        r=Rotation.from_euler('xyz',np.deg2rad([e.RX_axis*.001,e.RY_axis*.001,e.RZ_axis*.001]))
        return np.array([e.X_axis,e.Y_axis,e.Z_axis])*1e-6+r.apply(h.config['tcp_offset_m']),r

    def check_model(self,h,profile):
        h.observe(allow_target_rejected=True);q=self.joints(h)
        p,r=profile['model'].fk(q,profile['tool']);actual,rotation=self.measured(h)
        distance=float(np.linalg.norm(p-actual));angle=float(np.rad2deg((rotation.inv()*r).magnitude()))
        if distance>.003 or angle>1.5:
            self.emit('local_ik_fk_mismatch',side=h.side,position_error_m=distance,rotation_error_deg=angle,joint_deg=np.rad2deg(q).tolist())
            raise RuntimeError(f'{h.side}: local FK differs from controller by {distance*1000:.1f} mm / {angle:.2f} deg; local IK stopped')
        return q

    def setup(self,active):
        for side,h in self.controllers.items():
            if not active():return False
            h.arm.SearchAllMotorMaxAngleSpd();deadline=time.monotonic()+2
            while True:
                if not active():return False
                msg=h.arm.GetAllMotorAngleLimitMaxSpd()
                motors=msg.all_motor_angle_limit_max_spd.motor
                if all(motors[i].motor_num==i for i in range(1,7)) and time.time()-msg.time_stamp<2:break
                if time.monotonic()>deadline:raise RuntimeError(f'{side}: no complete controller joint-limit response')
                time.sleep(.02)
            lower=np.deg2rad([motors[i].min_angle_limit*.1 for i in range(1,7)])
            upper=np.deg2rad([motors[i].max_angle_limit*.1 for i in range(1,7)])
            if not (np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(upper>lower)):
                raise RuntimeError(f'{side}: invalid controller joint limits')
            q=self.joints(h);actual,rotation=self.measured(h);tool=np.array(h.config['tcp_offset_m'])
            choices=[]
            for offset in (0,1):
                model=Model(offset);p,r=model.fk(q,tool)
                choices.append((np.linalg.norm(p-actual)+.1*(rotation.inv()*r).magnitude(),model))
            model=min(choices,key=lambda x:x[0])[1]
            profile=dict(model=model,tool=tool,lower=lower,upper=upper)
            self.check_model(h,profile);self.profiles[side]=profile
            self.emit('local_ik_ready',side=side,dh_offset=model.offset,lower_deg=np.rad2deg(lower).tolist(),
                      upper_deg=np.rad2deg(upper).tolist(),software_velocity_limit=None,software_acceleration_limit=None,
                      fk_position_tolerance_mm=3,fk_rotation_tolerance_deg=1.5,
                      solve_position_tolerance_mm=2,solve_rotation_tolerance_deg=2,
                      joint_margin_deg=.2,solve_timeout_s=.18,max_joint_jump_deg=45,
                      continuity_weights=[.002,.0002],timing_method='nominal_unlimited')
        return True

    def solve(self,side,target,active,reference=None):
        h=self.controllers[side];profile=self.profiles[side];current=self.check_model(h,profile)
        if reference is not None:current=np.asarray(reference,float)
        lo=profile['lower']+np.deg2rad(.2);hi=profile['upper']-np.deg2rad(.2)
        goal=np.array(target['eef']);goal_r=Rotation.from_quat(goal[3:7]);end=time.monotonic()+.18
        seed=np.clip(current if reference is not None else self.previous.get(side,current),lo+1e-8,hi-1e-8)
        # Try stronger continuity first; retain a weak-regularization fallback
        # so a posture preference cannot silently replace pose acceptance.
        seeds=[(seed,.002),(np.clip(current,lo+1e-8,hi-1e-8),.0002)]
        for sign in (-1,1):
            value=current.copy();value[3]+=sign*.25;value[5]-=sign*.25
            seeds.append((np.clip(value,lo+1e-8,hi-1e-8),.002))
        best=None;timed_out=False
        def residual(q):
            if not active():raise IKTimeout('Local IK interrupted')
            if time.monotonic()>end:raise IKTimeout('Local IK solve deadline exceeded')
            p,r=profile['model'].fk(q,profile['tool'])
            return np.r_[p-goal[:3],.1*(goal_r.inv()*r).as_rotvec(),continuity_weight*(q-current)]
        for value,continuity_weight in seeds:
            try:sol=least_squares(residual,value,bounds=(lo,hi),max_nfev=65,ftol=1e-7,xtol=1e-7,gtol=1e-7).x
            except IKTimeout:timed_out=True;break
            p,r=profile['model'].fk(sol,profile['tool']);d=float(np.linalg.norm(p-goal[:3]));angle=float(np.rad2deg((goal_r.inv()*r).magnitude()))
            jump=float(np.max(abs(sol-current)))
            if d<=.002 and angle<=2 and jump<=np.deg2rad(45):
                score=np.linalg.norm(sol-current)+.5*jump
                if best is None or score<best[0]:best=(score,sol,d,angle,continuity_weight)
                # Small local changes need no extra restart work. Larger wrist
                # changes compare nearby alternatives within the same deadline.
                if jump<=np.deg2rad(8):break
        if best is None:
            self.emit('local_ik_rejected',side=side,reason='timeout' if timed_out else 'no_acceptable_local_solution',target_tcp=goal.tolist(),joint_deg=np.rad2deg(current).tolist())
            raise ValueError(f'{side}: local IK found no validated continuous solution within limits/deadline')
        _,q,d,angle,continuity_weight=best
        sdk=np.rint(np.rad2deg(q)*1000).astype(int)
        # Validate quantized commands too, rather than only floating-point results.
        quantized=np.deg2rad(sdk*.001);p,r=profile['model'].fk(quantized,profile['tool'])
        if np.linalg.norm(p-goal[:3])>.002 or np.rad2deg((goal_r.inv()*r).magnitude())>2:
            raise ValueError(f'{side}: quantized IK solution failed FK verification')
        self.emit('local_ik_solution',side=side,joint_deg=np.rad2deg(quantized).tolist(),position_error_mm=d*1000,
                  rotation_error_deg=angle,joint_step_deg=np.rad2deg(quantized-current).tolist(),continuity_weight=continuity_weight)
        return sdk.tolist()

    def retime(self,points_by_side,dt,active):
        """Use nominal sample times without software speed/acceleration caps."""
        if not active():return None
        count=len(next(iter(points_by_side.values())))-1
        times=np.arange(count+1,dtype=float)*dt
        curves={side:PchipInterpolator(times,points,axis=0) for side,points in points_by_side.items()}
        self.emit('local_ik_retimed',method='nominal_unlimited',
                  nominal_duration_s=float(times[-1]),duration_s=float(times[-1]),
                  software_velocity_limit=None,software_acceleration_limit=None,
                  lag_slowdown=False,intervals_s=np.diff(times).tolist())
        return times,curves

    def decode(self,target,active,reference=None):
        """Validate all selected-arm solutions before attaching joint goals."""
        targets=target.get('arms',{'right':target})
        solutions={side:self.solve(side,t,active,None if reference is None else reference[side])
                   for side,t in targets.items()}
        for side,t in targets.items():t['joint_sdk']=solutions[side]
        target['local_ik']=True
        return target

    @staticmethod
    def desired_gripper(target):
        closed=target.get('gripper_closed')
        if closed is not None:return closed if isinstance(closed,dict) else {'right':closed}
        widths=target['gripper_m']
        return {s:w==0 for s,w in widths.items()} if isinstance(widths,dict) else {'right':widths==0}

    def ensure_joint_mode(self,active,on_send):
        statuses=[h.arm.GetArmStatus().arm_status for h in self.controllers.values()]
        if self.mode_ready and all(int(s.mode_feed)==1 and int(s.arm_status)==0 for s in statuses):return True
        if not active():return False
        on_send();self.hardware.hold();sent=time.time();deadline=time.monotonic()+2
        while active():
            self.hardware.observe(allow_target_rejected=True)
            modes=[int(h.arm.GetArmStatus().arm_status.mode_feed) for h in self.controllers.values()]
            if self.hardware.last_feedback_time>sent and self.hardware.last_status_code==0 and all(x==1 for x in modes):
                now=time.monotonic()
                self.filters={s:JointFilter(self.joints(h),now) for s,h in self.controllers.items()} if self.filter_enabled else {}
                self.mode_ready=True;self.emit('local_ik_joint_mode_ready',joint_filter=self.filter_enabled,
                    filter_min_cutoff_hz=3.,filter_beta_rad=.8,filter_derivative_cutoff_hz=1.);return True
            if time.monotonic()>deadline:raise RuntimeError('Local IK: MOVE_J hold not confirmed NORMAL')
            time.sleep(.01)
        return False

    def execute_batch(self,actions,steps,decode_geometry,active,on_send,gripper_wait,fps):
        import copy
        begun=time.monotonic();plan=[]
        reference={s:self.check_model(h,self.profiles[s]) for s,h in self.controllers.items()}
        for index,action in enumerate(actions):
            if not active():return None
            try:target=self.decode(decode_geometry(action),active,reference)
            except ValueError as exc:
                self.emit('target_skipped',index=index,source='local_ik_guard',phase='planning',message=str(exc));continue
            goals={s:np.deg2rad(np.array(t['joint_sdk'])*.001) for s,t in target.get('arms',{'right':target}).items()}
            reference={s:q.copy() for s,q in goals.items()}
            plan.append((index,target,goals))
            if len(plan)>=steps:break
        self.emit('local_ik_batch_planned',targets=len(plan),planning_s=time.monotonic()-begun,command_hz=float(fps))
        if not plan:return 0
        if steps>=len(actions) and plan[-1][0]!=len(actions)-1:
            self.emit('local_ik_endpoint_unavailable',requested_index=len(actions)-1,
                      last_valid_index=plan[-1][0],message='Batch terminal target has no accepted IK; re-infer without executing this batch')
            return 0
        if not self.ensure_joint_mode(active,on_send):return None
        observed=self.hardware.observe()
        desired=({'left':bool(observed[7]),'right':bool(observed[15])} if len(observed)==16 else {'right':bool(observed[7])})
        segment=[];completed=0
        for i,item in enumerate(plan):
            index,target,goals=item;segment.append(item)
            next_desired=self.desired_gripper(target)
            changed=next_desired!=desired;last=i==len(plan)-1
            if changed or last:
                reason='gripper_transition_and_batch_end' if changed and last else 'gripper_transition' if changed else 'batch_end'
                if not self.execute_segment(segment,active,on_send,gripper_wait,fps,reason):return None
                completed+=len(segment);segment=[];desired=next_desired
        return completed

    def confirm_endpoint(self,target,goals,active,on_send,fps,reason):
        """Verify original TCP goal after gripper action; correct before advance."""
        start=time.monotonic();after_wall=time.time();stable=None;last_log=0;correction=False
        self.emit('local_ik_arrival_check',phase='started',reason=reason,
                  target_tcp=target['eef'],position_tolerance_mm=4,rotation_tolerance_deg=3,joint_tolerance_deg=1)
        while active():
            now=time.monotonic();observed=self.hardware.observe()
            distance,angle=error(target['eef'],observed)
            joint_error=max(float(np.max(abs(self.joints(self.controllers[s])-goals[s]))) for s in goals)
            arrived=(self.hardware.last_feedback_time>after_wall and distance<=.004 and
                     angle<=3 and joint_error<=np.deg2rad(1))
            stable=(stable or now) if arrived else None
            if now-last_log>=.25:
                self.emit('local_ik_arrival_check',phase='checking',reason=reason,
                          position_error_mm=distance*1000,rotation_error_deg=angle,joint_error_deg=float(np.rad2deg(joint_error)),correcting=not arrived)
                last_log=now
            if stable is not None and now-stable>=.1:
                self.emit('local_ik_arrival_check',phase='confirmed',reason=reason,
                          elapsed_s=now-start,position_error_mm=distance*1000,rotation_error_deg=angle,correction_required=correction)
                return True
            if now-start>10:
                from target_diagnostics import safe_snapshot
                self.emit('local_ik_arrival_failed',reason=reason,snapshot=safe_snapshot(self.hardware,target))
                raise RuntimeError('Required boundary TCP position/orientation not reached; next phase blocked')
            if not arrived:
                correction=True
                if not active():return False
                # Same validated terminal goal, not a newer inference or an
                # intermediate target; never change the gripper here.
                on_send();self.hardware.send(target)
            end=now+1/float(fps)
            while time.monotonic()<end:
                if not active():return False
                time.sleep(min(.002,max(0.,end-time.monotonic())))
        return False

    def execute_segment(self,plan,active,on_send,gripper_wait,fps,reason):
        import copy
        if not active():return False
        sides=list(self.controllers);target=plan[-1][1]
        measured_starts={s:self.check_model(self.controllers[s],self.profiles[s]) for s in sides}
        starts={s:(self.previous[s].copy() if s in self.previous and
                   np.max(abs(self.previous[s]-measured_starts[s]))<=np.deg2rad(1)
                   else measured_starts[s]) for s in sides}
        dt=1/float(fps)
        points={s:np.vstack([starts[s],*[item[2][s] for item in plan]]) for s in sides}
        timed=self.retime(points,dt,active)
        if timed is None:return False
        times,curves=timed;duration=float(times[-1]);nominal_duration=len(plan)*dt
        self.emit('local_ik_stream_segment',targets=len(plan),nominal_hz=float(fps),command_hz=float(fps),
                  nominal_duration_s=nominal_duration,duration_s=duration,time_scale=duration/nominal_duration,
                  timing_method='nominal_unlimited',arrival_reason=reason)
        start=time.monotonic();virtual=0.;next_tick=start;last_report=0;settled_since=None;next_index=0
        previous={s:starts[s].copy() for s in sides};goals=plan[-1][2];commands_sent=0;late_ticks=0
        while active():
            tick=time.monotonic();observed=self.hardware.observe(allow_target_rejected=True)
            if self.hardware.last_status_code!=0:
                from target_diagnostics import safe_snapshot
                self.emit('local_ik_controller_fault',snapshot=safe_snapshot(self.hardware,target))
                raise RuntimeError('Local IK: controller fault during joint streaming')
            measured={s:self.joints(self.controllers[s]) for s in sides}
            lag=max(float(np.max(abs(measured[s]-previous[s]))) for s in sides)
            # Wall-clock progression: no lag-dependent pause or time stretching.
            # Missed ticks never trigger a burst of delayed CAN commands.
            virtual=min(duration,tick-start)
            u=min(times[-1],virtual)
            raw_commands={s:curves[s](u) for s in sides}
            commands={s:self.filters[s].update(raw_commands[s],tick) if self.filter_enabled else raw_commands[s] for s in sides}
            adjustment=max(float(np.max(abs(commands[s]-raw_commands[s]))) for s in sides)
            raw_lag=max(float(np.max(abs(measured[s]-raw_commands[s]))) for s in sides)
            step=copy.deepcopy(target)
            for side,t in step.get('arms',{'right':step}).items():
                q=commands[side];p=self.profiles[side]
                if not np.isfinite(q).all() or np.any(q<p['lower']-1e-8) or np.any(q>p['upper']+1e-8):
                    raise RuntimeError('Local IK interpolated joint target outside controller limits')
                t['joint_sdk']=np.rint(np.rad2deg(q)*1000).astype(int).tolist()
            if not active():return False
            on_send();self.hardware.send(step);previous=commands;commands_sent+=1
            while next_index<len(plan) and u>=times[next_index+1]-1e-8:
                index,goal,_=plan[next_index];self.target_count+=1
                self.emit('command_target',target_id=f'local-{self.target_count}',index=index,execution_mode='local_ik_stream',
                          tcp=goal['eef'],controller_sdk=goal['cartesian_sdk'],gripper_m=goal['gripper_m'])
                next_index+=1
            final_distance,final_angle=error(target['eef'],observed)
            if tick-last_report>=.1:
                waypoint=min(next_index,len(plan)-1);tracking_goal=plan[waypoint][1]
                distance,angle=error(tracking_goal['eef'],observed)
                self.emit('tracking',eef=observed.tolist(),target=tracking_goal['eef'],position_error_m=distance,
                          rotation_error_deg=angle,execution_mode='local_ik_stream',joint_lag_deg=float(np.rad2deg(lag)),
                          joint_filter=self.filter_enabled,filter_adjustment_deg=float(np.rad2deg(adjustment)),
                          unfiltered_joint_lag_deg=float(np.rad2deg(raw_lag)))
                last_report=tick
            joint_error=max(float(np.max(abs(measured[s]-goals[s]))) for s in sides)
            arrived=virtual>=duration and joint_error<=np.deg2rad(1) and final_distance<=.004 and final_angle<=3
            settled_since=(settled_since or tick) if arrived else None
            if settled_since is not None and tick-settled_since>=.1:
                for s in sides:self.previous[s]=goals[s].copy()
                self.emit('local_ik_arrival_check',phase='confirmed',reason='before_'+reason,
                          target_index=plan[-1][0],target_tcp=target['eef'],
                          position_error_mm=final_distance*1000,rotation_error_deg=final_angle)
                self.emit('local_ik_stream_complete',arrival_reason=reason,targets=len(plan),elapsed_s=tick-start,
                          commands=commands_sent,late_ticks=late_ticks,effective_command_hz=commands_sent/max(tick-start,dt))
                # Gripper commands are applied at confirmed boundaries only.
                if not gripper_wait.send(target,active):return False
                return self.confirm_endpoint(target,goals,active,on_send,fps,'after_'+reason)
            if tick-start>max(10.,duration*3+3):
                from target_diagnostics import safe_snapshot
                self.emit('local_ik_tracking_timeout',snapshot=safe_snapshot(self.hardware,target))
                raise RuntimeError('Local IK continuous stream tracking timeout')
            next_tick+=dt
            if time.monotonic()>next_tick:
                late_ticks+=1;next_tick=time.monotonic()+dt
            while time.monotonic()<next_tick:
                if not active():return False
                time.sleep(min(.002,max(0.,next_tick-time.monotonic())))
        return False

    def execute(self,target,active,on_send,gripper_wait):
        # Compatibility for one-off calls; policy runs use execute_batch.
        goals={s:np.deg2rad(np.array(t['joint_sdk'])*.001) for s,t in target.get('arms',{'right':target}).items()}
        if not self.ensure_joint_mode(active,on_send):return False
        return self.execute_segment([(0,target,goals)],active,on_send,gripper_wait,30,'batch_end')
