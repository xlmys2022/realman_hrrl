// 1 kHz 实时部分。只给阻抗算法传入关节读数、控制器自己的机械臂模型和 FSM 指令。
// 场景只在最下方的采样/执行循环中出现，不能把孔位置或接触列表当成传感器。
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
using std::clamp;

// 参数来自 config.yaml，由 impedance.py 按相同顺序传入。
struct Parameters {
    double velocity_weight, stiffness_ratio, alpha[2], beta[2], gamma_alpha[2], gamma_beta[2];
    double ff_limit[2], ff_step[2], stiffness_step[2], filter_alpha, force_limit;
    double torque_step[6], speed_limit_pi[6];
};
static_assert(sizeof(Parameters)==30*sizeof(double));

struct Command {
    double p[3], R[9], v[6], wrench[6], stiffness[6], damping[6];
    double amplitude[6], frequency[6], phase_time;
    double delta_tau[6], delta_q[6];
};
struct State {
    double force[6], k[6], ff[6], base[6], measured[6], peak, clipped;
};

// Python 按 double 连续存放，编译时检查布局，避免边界越界。
static_assert(sizeof(Command)==61*sizeof(double));
static_assert(sizeof(State)==32*sizeof(double));

// 机器人自己的 FK。使用独立的 mjData，反馈残差绝不写入真实仿真关节。
static void impedance(const mjModel* arm, mjData* d, const Command& c, State& s,
                      const double* q, const double* dq, int tip, double time, const Parameters& g) {
    for (int i=0; i<6; ++i) {
        d->qpos[i] = q[i] + c.delta_q[i];
        d->qvel[i] = dq[i];
    }
    mj_kinematics(arm,d);
    mj_comPos(arm,d);
    mj_comVel(arm,d);
    mj_rne(arm,d,0,s.base); // 无加速度的逆动力学，包含科氏项、离心项和重力
    int b = arm->site_bodyid[tip];
    const double* R = d->xmat + 9*b;
    double tcp[3], J[36], e[6], velocity[6], relative[9], quat[4];
    mju_mulMatVec3(tcp,R,arm->site_pos+3*tip);
    mju_addTo3(tcp,d->xpos+3*b);
    mj_jac(arm,d,J,J+18,tcp,b);
    mju_mulMatVec(velocity,J,dq,6,6);
    mju_sub3(e,tcp,c.p);
    mju_mulMatMatT(relative,R,c.R,3,3,3);
    mju_mat2Quat(quat,relative);
    mju_quat2Vel(e+3,quat,1.0); // Log(R R_d^T)，误差采用实际减期望

    double oscillation[6], wave[6], W[6];
    for(int i=0;i<6;++i)
        wave[i]=c.amplitude[i]*std::sin(2*mjPI*c.frequency[i]*time);
    mju_mulMatVec3(oscillation,R,wave);
    mju_mulMatVec3(oscillation+3,R,wave+3);
    for (int i=0; i<6; ++i) {
        const bool linear=i<3;
        double de=velocity[i]-c.v[i];
        // Johannsmeier 等式 (3)-(6)：欧拉积分时采样周期和 1/T 抵消。
        // 力控轴不累计位置误差。切换阶段时限制刚度和前馈量的变化率。
        double err = c.stiffness[i]>0 ? e[i] : 0;
        const int j = linear ? 0 : 1;
        double eps = err + g.velocity_weight * de;
        double low = c.stiffness[i], high = low * g.stiffness_ratio;
        double dk = g.stiffness_step[j], df = g.ff_step[j], fmax = g.ff_limit[j];
        double next = clamp(s.k[i] + g.beta[j]*(eps*err - g.gamma_beta[j]*s.k[i]), low, high);
        s.k[i] += clamp(next - s.k[i], -dk, dk);
        double delta = g.alpha[j]*(eps - g.gamma_alpha[j]*s.ff[i]);
        s.ff[i] = clamp(s.ff[i] + clamp(delta, -df, df), -fmax, fmax);
        W[i]=c.wrench[i]+oscillation[i]-c.damping[i]*de;
        if (low>0) W[i]-=s.k[i]*err+s.ff[i];
        else s.ff[i]=0;
    }
    // J^T W 与动力学补偿相加得到传统控制器的关节力矩。
    double torque[6];
    mju_mulMatTVec(torque,J,W,6,6);
    mju_addTo(s.base,torque,6);
}

// MuJoCo 腕部读数包括工具负载。去除重力及其力矩后平移到轴尖，输出工具系外力。
static void read_wrist(const mjModel* arm, const mjData* fk, const double* sensor, State& s, int tip, double filter_alpha) {
    int tool=arm->site_bodyid[tip];
    double g[3], mg[3], moment[3], F[3], lever[3], W[6];
    mju_mulMatTVec3(g,fk->xmat+9*tool,arm->opt.gravity);
    mju_scl3(mg,g,arm->body_mass[tool]);
    mju_cross(moment,arm->body_ipos+3*tool,mg);
    for(int i=0;i<3;++i) F[i]=-sensor[i]-mg[i];
    mju_cross(lever,arm->site_pos+3*tip,F);
    for(int i=0;i<3;++i) {
        W[i]=F[i];
        W[i+3]=-sensor[i+3]-moment[i]-lever[i];
    }
    for(int i=0;i<6;++i) {
        s.force[i]+=filter_alpha*(W[i]-s.force[i]); // 一阶低通，约 32 Hz
        s.measured[i]=sensor[6+i];
    }
    s.peak=std::max(s.peak,mju_norm3(s.force));
}

extern "C" int advance(const mjModel* sim_model, mjData* sim, const mjModel* arm,
                       mjData* feedback, const Command* cmd, State* s, const Parameters* g, int tip, int steps) {
    for(int n=0;n<steps;++n) {
        impedance(arm,feedback,*cmd,*s,sim->qpos,sim->qvel,tip,cmd->phase_time+arm->opt.timestep*n,*g);
        for(int i=0;i<6;++i) {
            double requested=s->base[i]+cmd->delta_tau[i]; // RPL 加在输出端
            double lim=arm->actuator_ctrlrange[2*i+1];
            double rate=g->torque_step[i]; // N·m / ms
            // 上周期实测执行器力矩。首周期从重力平衡指令启动。
            double previous=sim->time==0 ? sim->ctrl[i] : s->measured[i];
            double applied=clamp(requested,previous-rate,previous+rate);
            sim->ctrl[i]=clamp(applied,-lim,lim);
            s->clipped+=std::abs(requested)>lim;
        }
        // 传感器补偿只使用原始编码器正解。与 mj_step 中采样的受力对应，
        // FK 在积分前求值。无反馈残差时可直接复用上面求得的旋转矩阵。
        if (mju_norm(cmd->delta_q,6)>0) {
            mju_copy(feedback->qpos,sim->qpos,6);
            mj_kinematics(arm,feedback);
        }
        mj_step(sim_model,sim);
        read_wrist(arm,feedback,sim->sensordata,*s,tip,g->filter_alpha);
        if(s->peak>g->force_limit || !std::isfinite(sim->qvel[0])) return 1;
        for(int i=0;i<6;++i) {
            if(std::abs(sim->qvel[i])>g->speed_limit_pi[i]*mjPI ||
               sim->qpos[i]<arm->jnt_range[2*i] || sim->qpos[i]>arm->jnt_range[2*i+1]) return 2;
        }
    }
    return 0;
}
