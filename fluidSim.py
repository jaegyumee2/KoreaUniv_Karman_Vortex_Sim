import taichi as ti

#Fluid Simulation with Taichi
#좌클릭으로 힘과 연기 주입
#SPACE로 모드 변경

ti.init(arch=ti.gpu)

N = 450     #Grid size
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(N, N)) #화면 출력용 픽셀버퍼



#region : 기본 변수 & 설정
#Scalar variables
dt = 0.01              #프레임 별 시간 간격
viscosity = 0          #유체 벡터장 점성 계수
diffusion = 0.001      #연기 확산 계수
dissipation = 0.5      #연기 감쇠 계수
velocity_space = 13    #속도 벡터장 렌더링 시 벡터의 간격 
brush_size = 30.0      #addForce가 적용될 범위

#Grid variables(SOA 구조)
u0 = ti.Vector.field(2, dtype=ti.f32, shape=(N, N)) #유체의 속도에 대한 1프레임 전 벡터장
u1 = ti.Vector.field(2, dtype=ti.f32, shape=(N, N)) #유체의 속도에 대한 현재 벡터장
u_source = ti.Vector.field(2, dtype=ti.f32, shape=(N, N)) #유체의 속도에 대한 1프레임 전 벡터장 원본 보관함. (Diffusion에서 사용)

s0 = ti.Vector.field(3, dtype=ti.f32, shape=(N, N)) #연기의 RGB 값에 대한 1프레임 전 벡터장
s1 = ti.Vector.field(3, dtype=ti.f32, shape=(N, N)) #연기의 RGB 값에 대한 현재 벡터장
s_source = ti.Vector.field(3, dtype=ti.f32, shape=(N, N)) #연기의 RGB 값에 대한 1프레임 전 벡터장 원본 보관함. (Diffusion에서 사용) 

pressure = ti.field(dtype=ti.f32, shape=(N, N)) #압력 스칼라장
presusre_jacobi = ti.field(dtype=ti.f32, shape=(N, N)) #Project의 Jacobi Iteration을 위한 임시 압력 스칼라장
divergence = ti.field(dtype=ti.f32, shape=(N, N)) #발산 스칼라장

#Particle
num_particles = 3000   #입자 수
particles = ti.Vector.field(2, dtype=ti.f32, shape=num_particles) #입자 위치 벡터장

#Mouse Tracking
prev_mouse_x = None
prev_mouse_y = None
#endregion



#region : 보조함수
#Divergence Computation
@ti.kernel
def divergence_compute(u1: ti.template(), divergence: ti.template()):   #발산 스칼라장 계산
    for i, j in u1:
        a = (i - 1 + N) % N     #이전 x 좌표
        b = (i + 1 + N) % N     #다음 x 좌표
        
        c = (j - 1 + N) % N     #이전 y 좌표
        d = (j + 1 + N) % N     #다음 y 좌표
        
        dx = u1[b, j].x - u1[a, j].x  #x축 속도 변화량
        dy = u1[i, d].y - u1[i, c].y  #y축 속도 변화량
        
        divergence[i, j] = 0.5 * (dx + dy)  #[i,j] 위치에서의 발산 스칼라값

#Gradient Computation
@ti.kernel
def gradient_compute(pressure: ti.template(), u1: ti.template()):     #푸아송 연산 후 압력 스칼라장 계산
    for i, j in pressure:
        a = (i - 1 + N) % N     #이전 x 좌표
        b = (i + 1 + N) % N     #다음 x 좌표
        
        c = (j - 1 + N) % N     #이전 y 좌표
        d = (j + 1 + N) % N     #다음 y 좌표
        
        dx_pressure = (pressure[b, j] - pressure[a, j]) * 0.5  #x축 압력 변화량
        dy_pressure = (pressure[i, d] - pressure[i, c]) * 0.5  #y축 압력 변화량
        
        u1[i, j].x -= dx_pressure   #[i,j] 위치에서의 x축 속도 보정
        u1[i, j].y -= dy_pressure   #[i,j] 위치에서의 y축 속도 보정
        
#Jacobi pressure
@ti.kernel
def jacobi_pressure(pressure: ti.template(), pressure_jacobi: ti.template(), divergence: ti.template()):    #라플라시안 계산을 위한 Jacobi Iteration
    for i, j in pressure:
        a = (i - 1 + N) % N     #이전 x 좌표
        b = (i + 1 + N) % N     #다음 x 좌표
        
        c = (j - 1 + N) % N     #이전 y 좌표
        d = (j + 1 + N) % N     #다음 y 좌표
        
        #상하좌우 네 방향의 압력 스칼라값을 가져옴
        p_a = pressure[a,j]
        p_b = pressure[b,j]
        p_c = pressure[i,c]
        p_d = pressure[i,d]
        
        pressure_jacobi[i, j] = (p_a + p_b + p_c + p_d - divergence[i, j]) * 0.25   #[i,j] 위치에서의 압력 스칼라값 계산
        
#Jacobi diffusion for viscosity and smoke diffusion
@ti.kernel
def jacobi_diffusion(x_old: ti.template(), x_new: ti.template(), x_source: ti.template(), alpha: ti.f32, beta: ti.f32): #점성과 연기 확산을 위한 Jacobi Iteration
    for i, j in x_new:
        a = (i - 1 + N) % N     #이전 x 좌표
        b = (i + 1 + N) % N     #다음 x 좌표
        
        c = (j - 1 + N) % N     #이전 y 좌표
        d = (j + 1 + N) % N     #다음 y 좌표
        
        x_sum = x_old[a, j] + x_old[b, j] + x_old[i, c] + x_old[i, d]  #[i,j] 위치에서의 주변 4방향 값 합
        x_new[i, j] = (x_source[i, j] + alpha * x_sum) * beta   #[i,j] 위치에서의 새로운 값 계산
                
#copy function for x_source
@ti.kernel
def copy_field(x1: ti.template(), x0: ti.template()):  #x1에 x0 복사
    for i, j in x1:
        x1[i, j] = x0[i, j]   #x0의 값을 x1에 복사
        
#Bilinear Interpolation
@ti.func
def bilerp(x: ti.template(), pos: ti.template()):  #씽선형 보간법
    #음수 방지를 위한 확실한 floor
    x0_f = ti.floor(pos.x) 
    y0_f = ti.floor(pos.y) 
    
    x0 = int(x0_f) % N  #x 좌표의 왼쪽 정수
    x1 = (x0 + 1) % N   #x 좌표의 오른쪽 정수
    y0 = int(y0_f) % N  #y 좌표의 아래쪽 정수
    y1 = (y0 + 1) % N   #y 좌표의 위쪽 정수
    
    tx = pos.x - x0_f   #x 좌표에서의 보간 비율
    ty = pos.y - y0_f   #y 좌표에서의 보간 비율
    
    #좌표가 그리드 범위를 벗어나지 않도록 제한
    x0 = (x0 + N) % N
    x1 = (x1 + N) % N
    y0 = (y0 + N) % N
    y1 = (y1 + N) % N
    
    #쌍선형 보간법 계산
    f00 = x[x0, y0]  #[x0,y0]에서의 벡터값
    f10 = x[x1, y0]  #[x1,y0]에서의 벡터값
    f01 = x[x0, y1]  #[x0,y1]에서의 벡터값
    f11 = x[x1, y1]  #[x1,y1]에서의 벡터값
        
    return (f00 * (1 - tx) * (1 - ty) + f10 * tx * (1 - ty) + f01 * (1 - tx) * ty + f11 * tx * ty)   #보간된 값 반환
#endregion




#region : 주요 시뮬레이션 함수
#AddForce
@ti.kernel
def addForce(u: ti.template(), s: ti.template(), mx: ti.f32, my: ti.f32, dx: ti.f32, dy: ti.f32): #연기 발생점에 힘 추가
    for i, j in u:
        dist = ti.sqrt((i - mx) ** 2 + (j - my) ** 2)
        if dist < brush_size:
            decrease = ti.random()
            
            u[i,j].x += dx * decrease * 1000.0
            u[i,j].y += dy * decrease * 1000.0
            
            color = ti.Vector([ti.abs(dx) * 5, ti.abs(dy) * 5, ti.abs(dx+dy) * 5])
            s[i,j] += color * decrease
    
#Transport for both velocity and smoke
@ti.kernel
def transport_both(u0: ti.template(), u1: ti.template(), s0: ti.template(), s1: ti.template(), dt: ti.f32):  #속도 벡터장과 연기 벡터장에 대한 advection
    for i, j in u1:
        pos = ti.Vector([i, j]) - dt * u1[i, j]  #[i,j] 위치에서의 이전 위치 계산
        u1[i, j] = bilerp(u0, pos)   #[i,j] 위치에서의 보간된 속도 벡터값 계산
        s1[i, j] = bilerp(s0, pos)   #[i,j] 위치에서의 보간된 연기 벡터값 계산     
        
#Diffuse(Viscosity)
def diffuse(x_old: ti.template(), x_new: ti.template(), x_source: ti.template(), diff: ti.f32, dt: ti.f32):  #점성 및 연기 확산
    alpha = diff * dt * N * N   #Jacobi Iteration을 위한 alpha 계산
    beta = 1.0 / (1.0 + 4.0 * alpha)        #Jacobi Iteration을 위한 beta 계산
    
    for _ in range(20):   #20번 반복하여 Jacobi Iteration 수행
        jacobi_diffusion(x_old, x_new, x_source, alpha, beta)   #[i,j] 위치에서의 새로운 값 계산
        x_new, x_old = x_old, x_new   #x_new와 x_old를 교환하여 다음 반복에서 사용
        
    x_new, x_old = x_old, x_new   #마지막 반복 후 x_new와 x_old를 교환하여 최종 결과를 x_new에 저장
        
#Project
def project(u1: ti.template(), pressure: ti.template(), pressure_jacobi: ti.template(), divergence: ti.template()):  #발산 제거
    divergence_compute(u1, divergence)   #발산 스칼라장 계산
    
    pressure.fill(0.0)          #압력 스칼라장 초기화
    pressure_jacobi.fill(0.0)   #임시 압력 스칼라장 초기화
    
    #fps 향상을 위해 반복 횟수 40 -> 20으로 감소
    for _ in range(20):   #40번 반복하여 Jacobi Iteration 수행
        jacobi_pressure(pressure, pressure_jacobi, divergence)   #발산 스칼라장을 이용해 압력 스칼라값 계산
        pressure, pressure_jacobi = pressure_jacobi, pressure    #pressure와 pressure_jacobi를 교환하여 다음 반복에서 사용
        
    gradient_compute(pressure, u1)   #푸아송 연산 후 압력 스칼라장 이용해 속도 벡터장 수정

#Dissipate
@ti.kernel
def dissipate(s1: ti.template(), dissipation: ti.f32, dt: ti.f32):  #연기 감쇠
    for i, j in s1:
        s1[i, j] *= 1/(1.0 + dissipation * dt)   #[i,j] 위치에서의 연기 감쇠 

#Render
@ti.kernel
def render(mode: ti.i32, velocity_space: ti.i32):  #렌더링 모드에 따라 픽셀버퍼에 색상값 저장
    for i, j in pixels:
        if mode == 0: #연기 벡터장 렌더링
            pixels[i, j] = s1[i, j]
        
        if mode == 1: #속도 벡터장 렌더링
            pixels[i, j] = ti.Vector([0.0, 0.0, 0.0])   #배경을 검은색으로 초기화
            
            center_x = i // velocity_space * velocity_space + velocity_space // 2   #중심 grid의 x좌표
            center_y = j // velocity_space * velocity_space + velocity_space // 2   #중심 y좌표
            
            center_x = ti.max(0, ti.min(center_x, N- 1))   #중심 grid의 x좌표 제한
            center_y = ti.max(0, ti.min(center_y, N- 1))   #중심 grid의 y좌표 제한
            
            vector = u1[center_x, center_y]   #중심 grid의 속도 벡터값
            speed = ti.sqrt(vector.x ** 2 + vector.y ** 2)   #중심 gird의 벡터 크기
            
            dx = i - center_x   #로컬 grid의 중심으로부터 x좌표 차이
            dy = j - center_y   #로컬 grid의 중심으로부터 y좌표 차이
            
            dist = ti.sqrt(dx ** 2 + dy ** 2)   #로컬 벡터의 중심으로부터 거리
            
            if speed < 0.1: #속도가 굉잫이 작으면
                if dist < 1.0:   #속도 벡터장 렌더링 시 벡터의 중심에서의 거리 < 1.0이면
                    pixels[i, j] = ti.Vector([0.9, 0.9, 0.9])   #회색으로 렌더링
            else:
                center_dir_x = vector.x / speed   #중심 벡터의 x축 방향 벡터
                center_dir_y = vector.y / speed   #중심 벡터의 y축 방향 벡터
                
                proj_length = dx * center_dir_x + dy * center_dir_y   #로컬 벡터의 중심으로부터의 투영 길이
                proj_width = dx * center_dir_y - dy * center_dir_x   #로컬 벡터의 중심으로부터의 투영 너비
                
                max_len = velocity_space * 0.9 #속도 벡터장 렌더링 시 벡터의 최대 길이
                stick_len = ti.min(speed, max_len)   #속도 벡터장 렌더링 시 벡터의 길이 제한
                
                if 0.0 <= proj_length <= stick_len and ti.abs(proj_width) <= 1.0:   #로컬 벡터의 중심으로부터의 투영 길이가 0~벡터 길이 사이이고, 투영 너비가 1.0보다 작으면
                    pixels[i, j] = ti.Vector([0.9, 0.9, 0.9])   #회색으로 렌더링
                    
        if mode == 2: #압력장 렌더링
            pixels[i, j] = ti.Vector([1.0, 1.0, 1.0])   #배경을 흰색으로 초기화
            p = pressure[i, j] * 0.075   #[i,j] 위치에서의 압력 스칼라값

            r = 0.0
            g = 0.0
            b = 0.0
            
            if p > 0:   #압력 스칼라값이 양수이면
                r = 1.0
                g = ti.max(0.0, 1.0 - p)   #압력 스칼라값이 클수록 초록색 감소
                b = ti.max(0.0, 1.0 - p)   #압력 스칼라값이 클수록 파란색 감소
            else:   #압력 스칼라값이 음수이면
                r = ti.max(0.0, 1.0 + p)   #압력 스칼라값이 작을수록 빨간색 감소
                g = ti.max(0.0, 1.0 + p)   #압력 스칼라값이 작을수록 초록색 감소
                b = 1.0     
            pixels[i, j] = ti.Vector([r, g, b])   #RGB 색상으로 렌더링
            
        if mode == 3: #Fluid Sim 파티클 렌더링
            pixels[i, j] = ti.Vector([0.0, 0.0, 0.0])   #배경을 검은색으로 초기화

#ESC button
def esc_button(gui: ti.GUI, e: ti.GUI.Event):  #ESC 버튼 클릭 시 종료
    if e.key == ti.GUI.ESCAPE:
        gui.running = False

#SPACE button
def space_button(gui: ti.GUI, e: ti.GUI.Event, mode: ti.i32):  #SPACE 버튼 클릭 시 렌더링 모드 변경
    if e.key == ti.GUI.SPACE:
        mode = (mode + 1) % 4   #렌더링 모드 변경 : 0 -> 1 -> 2 -> 3 -> 0
    return mode

#LMB button
def lmb_button(gui: ti.GUI):  #LMB 버튼 클릭 시 장애물 이동
    global prev_mouse_x, prev_mouse_y
    if(gui.is_pressed(ti.GUI.LMB)):
        mouse_x, mouse_y = gui.get_cursor_pos()   #마우스 좌표 가져오기
        
        if prev_mouse_x is not None and prev_mouse_y is not None:
            dx = mouse_x - prev_mouse_x
            dy = mouse_y - prev_mouse_y
            
            if abs(dx) > 0 or abs(dy) > 0:
                addForce(u0, s0, mouse_x * N, mouse_y * N, dx, dy)
                
        prev_mouse_x = mouse_x
        prev_mouse_y = mouse_y
    else:
        prev_mouse_x = None
        prev_mouse_y = None
        
#Particle Start
@ti.kernel
def initialize_particle():  #입자 초기 위치 설정
    for i in range(num_particles):
        particles[i] = ti.Vector([ti.random() * N, ti.random() * N])   #입자 위치를 랜덤하게 설정
        
#Particle Advection
@ti.kernel
def particle_advection(u1: ti.template(),dt: ti.f32):  #입자 이동
    for i in particles:
        p = particles[i]   #입자 위치 가져오기
        
        speed = bilerp(u1, p) * 2   #입자 위치에서의 속도 벡터값 가져오기
        
        p += speed * dt   #입자 위치 업데이트
        
        p.x = p.x - ti.floor(p.x / float(N)) * float(N)   #입자 위치를 왼쪽 벽면으로 제한
        p.y = p.y - ti.floor(p.y / float(N)) * float(N)   #입자 위치를 랜덤하게 설정
            
        particles[i] = p   #입자 위치 업데이트
#endregion



#region : Main Loop
def main():
    #loop에서 전역 변수 사용을 위해 global 선언
    global dt, viscosity, diffusion, dissipation, u0, u1, u_source, s0, s1, s_source, pressure, presusre_jacobi, divergence, particles
    
    gui = ti.GUI("Fluid Sim - Test", res=(N, N))

    s0.fill(0)   #배경을 검은색으로 초기화
    s1.fill(0)   #배경을 검은색으로 초기화
    
    mode = 0
    
    initialize_particle()   #입자 초기 위치 설정
    
    while gui.running:
        for e in gui.get_events(ti.GUI.PRESS):   #GUI 이벤트 처리
            esc_button(gui, e)  #ESC 버튼 클릭 시 종료
            mode = space_button(gui, e, mode)   #SPACE 버튼 클릭 시 렌더링 모드 변경
            
        lmb_button(gui)   #LMB 버튼 클릭 시 힘 발생
                     
        transport_both(u0, u1, s0, s1, dt)   #속도 벡터장과 연기 벡터장에 대한 advection    
        
        particle_advection(u1, dt)   #입자 이동
        
        #fps 향상을 위해 제외 : 어짜피 viscosity, diffusion 값이 0이므로 Jacobi Iteration 수행해도 변화 없음
        copy_field(u_source, u1)   #현재 속도 벡터장을 이전 속도 벡터장으로 복사
        copy_field(s_source, s1)   #현재 연기 벡터장을 이전 연기 벡터장으로 복사
        # diffuse(u1, u0, u_source, viscosity, dt)   #속도 벡터장에 대한 점성
        diffuse(s1, s0, s_source, diffusion, dt)   #연기 벡터장에 대한 확산
                    
        project(u1, pressure, presusre_jacobi, divergence)   #발산 제거
        dissipate(s1, dissipation, dt)   #연기 감쇠
                    
        u0, u1 = u1, u0   #현재 속도 벡터장을 이전 속도 벡터장으로 복사
        s0, s1 = s1, s0   #현재 연기 벡터장을 이전 연기 벡터장으로 복사
            
        render(mode, velocity_space)    #s1을 픽섹 그리드로 복사
        gui.set_image(pixels)   #GUI 창에 픽셀 데이터 젇날
        
        if mode == 3:
            particle_pos = particles.to_numpy() / float(N)   #입자 위치를 numpy 배열로 변환
            gui.circles(particle_pos, radius=1.5, color=0xFFFFFF)   #입자 위치를 GUI 창에 원으로 표시
            
        gui.show()  #화면 출력
#endregion



if __name__ == "__main__":
    main()
