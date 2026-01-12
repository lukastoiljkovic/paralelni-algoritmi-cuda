import os
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit  # inicijalizuje CUDA kontekst
from pycuda.compiler import SourceModule
import time
import struct

# Učitavanje CUDA kernela (CACHE se kompajlira samo jednom)

_CUDA_MOD = None

def load_kernels():
    global _CUDA_MOD
    if _CUDA_MOD is None:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        cuda_dir = os.path.join(BASE_DIR, "cuda")

        cu_files = [
            "diffusion_step_kernel.cu",
            "apply_sources_kernel.cu",
            "count_danger_kernel.cu",
            "count_ever_dangerous_kernel.cu",
            "region_hotspot_stats_kernel.cu",
            "count_danger_kernel_typed.cu",
            "region_hotspot_stats_kernel_typed.cu",
        ]

        code = ""
        for fname in cu_files:
            path = os.path.join(cuda_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                code += "\n// ===== " + fname + " =====\n"
                code += f.read() + "\n"

        _CUDA_MOD = SourceModule(
            code,
            include_dirs=[cuda_dir], 
            no_extern_c=False
        )
    return _CUDA_MOD

def get_kernels():
    """Vraća PyCUDA funkcije (kompajlirane i cachirane)."""
    mod = load_kernels()
    return {
        # Task 1
        "diffusion": mod.get_function("diffusion_step_kernel"),
        "sources": mod.get_function("apply_sources_kernel"),

        # Task 2
        "count_danger": mod.get_function("count_danger_kernel"),
        "count_ever_dangerous": mod.get_function("count_ever_dangerous_kernel"),

        # Task 3
        "region": mod.get_function("region_hotspot_stats_kernel"),

        # BONUS
        "count_danger_typed": mod.get_function("count_danger_kernel_typed"),
        "region_typed": mod.get_function("region_hotspot_stats_kernel_typed"),
    }

# ============================================================================
# BONUS helper: upload profila u constant memory
# ============================================================================

def upload_region_profiles(mod, region_profiles, max_types=10):
    """
    Kopira regione profile (danger_threshold, alpha) u constant memory `d_region_profiles`.

    region_profiles može biti:
    - lista dict-ova: {"danger_threshold": 0.3, "alpha": 1.0}
    - lista tuple-ova: (0.3, 1.0)

    U kernels.cu je MAX_TYPES = 10.
    """
    assert len(region_profiles) <= max_types, f"Previše tipova: {len(region_profiles)} > MAX_TYPES({max_types})"

    profiles_bytes = b""
    for p in region_profiles:
        if isinstance(p, dict):
            dt = float(p["danger_threshold"])
            a = float(p["alpha"])
        else:
            dt = float(p[0])
            a = float(p[1])
        profiles_bytes += struct.pack("ff", dt, a)

    d_ptr, d_size = mod.get_global("d_region_profiles")
    assert len(profiles_bytes) <= d_size, f"Profile buffer ({len(profiles_bytes)}) veći od constant mem simbola ({d_size})!"
    cuda.memcpy_htod(d_ptr, profiles_bytes)

# ============================================================================
# Inicijalizacija simulacije (Task 1/2/3)
# ============================================================================

def initialize_grid(H, W, num_sources=3, num_cleaners=2):
    """
    Inicijalizuje mrežu sa koncentracijama i tipovima ćelija

    cell_type:
      0 = obična
      1 = izvor
      2 = čistač

    Returns:
        conc: float32 (H,W)
        cell_type: uint8 (H,W)
    """
    conc = np.zeros((H, W), dtype=np.float32)
    cell_type = np.zeros((H, W), dtype=np.uint8)

    np.random.seed(42)

    # Izvori: u centralnom području
    for _ in range(num_sources):
        i = np.random.randint(H // 4, 3 * H // 4)
        j = np.random.randint(W // 4, 3 * W // 4)
        cell_type[i, j] = 1
        print(f"  Izvor zagađenja na poziciji: ({i}, {j})")

    # Čistači: bilo gdje, ali ne na izvor
    for _ in range(num_cleaners):
        i = np.random.randint(0, H)
        j = np.random.randint(0, W)
        while cell_type[i, j] == 1:
            i = np.random.randint(0, H)
            j = np.random.randint(0, W)
        cell_type[i, j] = 2
        print(f"  Čistač na poziciji: ({i}, {j})")

    return conc, cell_type

# ============================================================================
# ZADATAK 1 - Simulacija difuzije
# ============================================================================

def run_diffusion_simulation(H, W, T, decay, source_value, absorb_value,
                             num_sources=3, num_cleaners=2, verbose=True):
    """
    Pokreće simulaciju širenja zagađenja (Task 1)
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Pokrećem simulaciju: {H}x{W} mreža, {T} koraka")
        print(f"{'='*60}")

    conc_host, cell_type_host = initialize_grid(H, W, num_sources, num_cleaners)

    conc_gpu = cuda.mem_alloc(conc_host.nbytes)
    conc_temp_gpu = cuda.mem_alloc(conc_host.nbytes)
    cell_type_gpu = cuda.mem_alloc(cell_type_host.nbytes)

    cuda.memcpy_htod(conc_gpu, conc_host)
    cuda.memcpy_htod(cell_type_gpu, cell_type_host)

    kernels = get_kernels()
    diffusion_kernel = kernels["diffusion"]
    sources_kernel = kernels["sources"]

    block_size = (16, 16, 1)
    grid_size = (
        (W + block_size[0] - 1) // block_size[0],
        (H + block_size[1] - 1) // block_size[1],
        1
    )

    if verbose:
        print(f"\nKonfiguracija:")
        print(f"  Block size: {block_size}")
        print(f"  Grid size: {grid_size}")

    progress_every = max(1, T // 10)

    cuda.Context.synchronize()
    start_time = time.perf_counter()

    for step in range(T):
        diffusion_kernel(
            conc_gpu, conc_temp_gpu,
            np.int32(H), np.int32(W),
            np.float32(decay),
            block=block_size, grid=grid_size
        )

        conc_gpu, conc_temp_gpu = conc_temp_gpu, conc_gpu

        sources_kernel(
            conc_gpu, cell_type_gpu,
            np.int32(H), np.int32(W),
            np.float32(source_value),
            np.float32(absorb_value),
            block=block_size, grid=grid_size
        )

        if verbose and ((step + 1) % progress_every == 0):
            print(f"  Korak {step + 1}/{T}")

    cuda.Context.synchronize()
    execution_time = time.perf_counter() - start_time

    conc_result = np.empty_like(conc_host)
    cuda.memcpy_dtoh(conc_result, conc_gpu)

    if verbose:
        print(f"\nVreme izvršavanja: {execution_time:.4f} sekundi")
        print(f"Prosečna koncentracija: {np.mean(conc_result):.6f}")
        print(f"Maksimalna koncentracija: {np.max(conc_result):.6f}")

    return conc_result, cell_type_host, execution_time

# ============================================================================
# ZADATAK 2 - Praćenje rizika
# ============================================================================

def run_risk_tracking_simulation(H, W, T, decay, source_value, absorb_value,
                                 danger_threshold, num_sources=3, num_cleaners=2):
    """
    Simulacija sa praćenjem rizika (Task 2)
    """
    print(f"\n{'='*60}")
    print(f"ZADATAK 2: Praćenje rizika kroz vreme")
    print(f"{'='*60}")

    conc_host, cell_type_host = initialize_grid(H, W, num_sources, num_cleaners)
    danger_count_host = np.zeros((H, W), dtype=np.int32)

    conc_gpu = cuda.mem_alloc(conc_host.nbytes)
    conc_temp_gpu = cuda.mem_alloc(conc_host.nbytes)
    cell_type_gpu = cuda.mem_alloc(cell_type_host.nbytes)
    danger_count_gpu = cuda.mem_alloc(danger_count_host.nbytes)
    danger_counter_gpu = cuda.mem_alloc(np.int32().nbytes)

    cuda.memcpy_htod(conc_gpu, conc_host)
    cuda.memcpy_htod(cell_type_gpu, cell_type_host)
    cuda.memcpy_htod(danger_count_gpu, danger_count_host)
    cuda.memcpy_htod(danger_counter_gpu, np.int32(0))

    kernels = get_kernels()
    diffusion_kernel = kernels["diffusion"]
    sources_kernel = kernels["sources"]
    count_danger_kernel = kernels["count_danger"]
    count_ever_dangerous_kernel = kernels["count_ever_dangerous"]

    block_size = (16, 16, 1)
    grid_size = (
        (W + block_size[0] - 1) // block_size[0],
        (H + block_size[1] - 1) // block_size[1],
        1
    )

    print(f"\nParametri:")
    print(f"  Mreža: {H}x{W}")
    print(f"  Broj koraka: {T}")
    print(f"  Prag opasnosti: {danger_threshold}")

    progress_every = max(1, T // 10)

    cuda.Context.synchronize()
    start_time = time.perf_counter()

    for step in range(T):
        diffusion_kernel(
            conc_gpu, conc_temp_gpu,
            np.int32(H), np.int32(W),
            np.float32(decay),
            block=block_size, grid=grid_size
        )
        conc_gpu, conc_temp_gpu = conc_temp_gpu, conc_gpu

        sources_kernel(
            conc_gpu, cell_type_gpu,
            np.int32(H), np.int32(W),
            np.float32(source_value),
            np.float32(absorb_value),
            block=block_size, grid=grid_size
        )

        count_danger_kernel(
            conc_gpu, danger_count_gpu,
            np.int32(H), np.int32(W),
            np.float32(danger_threshold),
            block=block_size, grid=grid_size
        )

        if (step + 1) % progress_every == 0:
            print(f"  Korak {step + 1}/{T}")

    # Broji ćelije koje su ikad bile opasne
    count_ever_dangerous_kernel(
        danger_count_gpu,
        np.int32(H), np.int32(W),
        danger_counter_gpu,
        block=block_size, grid=grid_size
    )

    cuda.Context.synchronize()
    end_time = time.perf_counter()

    conc_result = np.empty_like(conc_host)
    danger_count_result = np.empty_like(danger_count_host)
    danger_counter_result = np.empty(1, dtype=np.int32)

    cuda.memcpy_dtoh(conc_result, conc_gpu)
    cuda.memcpy_dtoh(danger_count_result, danger_count_gpu)
    cuda.memcpy_dtoh(danger_counter_result, danger_counter_gpu)

    print(f"\nRezultati:")
    print(f"  Vreme izvršavanja: {end_time - start_time:.4f} sekundi")
    print(f"  Broj ćelija koje su bile opasne: {danger_counter_result[0]}/{H*W}")
    print(f"  Procenat: {100.0 * danger_counter_result[0] / (H*W):.2f}%")
    print(f"  Maksimalno vreme u opasnoj zoni: {np.max(danger_count_result)} koraka")
    if np.any(danger_count_result > 0):
        print(f"  Prosečno vreme (opasne ćelije): {np.mean(danger_count_result[danger_count_result > 0]):.2f} koraka")

    return conc_result, cell_type_host, danger_count_result, danger_counter_result[0]

# ============================================================================
# ZADATAK 3 - Analiza regiona
# ============================================================================

def run_region_analysis(H, W, R, C, T, decay, source_value, absorb_value,
                        danger_threshold, alpha, num_sources=3, num_cleaners=2):
    """
    Simulacija sa analizom regiona i lokalnih žarišta (Task 3)
    """
    print(f"\n{'='*60}")
    print(f"ZADATAK 3: Analiza regiona i lokalnih žarišta")
    print(f"{'='*60}")

    assert H % R == 0, f"Visina {H} mora biti deljiva sa {R}"
    assert W % C == 0, f"Širina {W} mora biti deljiva sa {C}"
    assert R * C <= 1024, f"Region {R}x{C}={R*C} prelazi max block size 1024!"

    num_regions_h = H // R
    num_regions_w = W // C
    num_regions = num_regions_h * num_regions_w

    print(f"\nKonfiguracija regiona:")
    print(f"  Dimenzije regiona: {R}x{C} = {R*C} niti")
    print(f"  Broj regiona: {num_regions_h}x{num_regions_w} = {num_regions}")
    print(f"  Alpha parametar: {alpha}")

    conc_host, cell_type_host = initialize_grid(H, W, num_sources, num_cleaners)
    danger_count_host = np.zeros((H, W), dtype=np.int32)
    region_means_host = np.zeros(num_regions, dtype=np.float32)
    region_stds_host = np.zeros(num_regions, dtype=np.float32)
    is_hotspot_host = np.zeros((H, W), dtype=np.uint8)

    conc_gpu = cuda.mem_alloc(conc_host.nbytes)
    conc_temp_gpu = cuda.mem_alloc(conc_host.nbytes)
    cell_type_gpu = cuda.mem_alloc(cell_type_host.nbytes)
    danger_count_gpu = cuda.mem_alloc(danger_count_host.nbytes)
    region_means_gpu = cuda.mem_alloc(region_means_host.nbytes)
    region_stds_gpu = cuda.mem_alloc(region_stds_host.nbytes)
    is_hotspot_gpu = cuda.mem_alloc(is_hotspot_host.nbytes)

    cuda.memcpy_htod(conc_gpu, conc_host)
    cuda.memcpy_htod(cell_type_gpu, cell_type_host)
    cuda.memcpy_htod(danger_count_gpu, danger_count_host)

    kernels = get_kernels()
    diffusion_kernel = kernels["diffusion"]
    sources_kernel = kernels["sources"]
    count_danger_kernel = kernels["count_danger"]
    region_kernel = kernels["region"]

    block_size = (16, 16, 1)
    grid_size = (
        (W + block_size[0] - 1) // block_size[0],
        (H + block_size[1] - 1) // block_size[1],
        1
    )

    print("\nPokrećem simulaciju...")
    progress_every = max(1, T // 10)

    cuda.Context.synchronize()
    start_time = time.perf_counter()

    for step in range(T):
        diffusion_kernel(
            conc_gpu, conc_temp_gpu,
            np.int32(H), np.int32(W),
            np.float32(decay),
            block=block_size, grid=grid_size
        )
        conc_gpu, conc_temp_gpu = conc_temp_gpu, conc_gpu

        sources_kernel(
            conc_gpu, cell_type_gpu,
            np.int32(H), np.int32(W),
            np.float32(source_value),
            np.float32(absorb_value),
            block=block_size, grid=grid_size
        )

        count_danger_kernel(
            conc_gpu, danger_count_gpu,
            np.int32(H), np.int32(W),
            np.float32(danger_threshold),
            block=block_size, grid=grid_size
        )

        if (step + 1) % progress_every == 0:
            print(f"  Korak {step + 1}/{T}")

    print("\nAnaliziram regione...")

    region_block_size = (C, R, 1)
    region_grid_size = (num_regions_w, num_regions_h, 1)

    shared_mem_size = R * C * (np.int32().nbytes + np.float32().nbytes)
    print(f"  Shared memory: {shared_mem_size} bytes")

    region_kernel(
        danger_count_gpu,
        np.int32(H), np.int32(W),
        np.int32(R), np.int32(C),
        region_means_gpu,
        region_stds_gpu,
        is_hotspot_gpu,
        np.float32(alpha),
        block=region_block_size,
        grid=region_grid_size,
        shared=shared_mem_size
    )

    cuda.Context.synchronize()
    end_time = time.perf_counter()

    danger_count_result = np.empty_like(danger_count_host)
    region_means_result = np.empty_like(region_means_host)
    region_stds_result = np.empty_like(region_stds_host)
    is_hotspot_result = np.empty_like(is_hotspot_host)

    cuda.memcpy_dtoh(danger_count_result, danger_count_gpu)
    cuda.memcpy_dtoh(region_means_result, region_means_gpu)
    cuda.memcpy_dtoh(region_stds_result, region_stds_gpu)
    cuda.memcpy_dtoh(is_hotspot_result, is_hotspot_gpu)

    total_hotspots = np.sum(is_hotspot_result)

    print(f"\nRezultati:")
    print(f"  Vreme izvršavanja: {end_time - start_time:.4f} sekundi")
    print(f"  Ukupan broj žarišta: {total_hotspots}")
    print(f"  Procenat žarišta: {100.0 * total_hotspots / (H*W):.2f}%")
    print(f"\nStatistika regiona:")
    print(f"  Prosečna srednja vrednost: {np.mean(region_means_result):.4f}")
    print(f"  Prosečna std devijacija: {np.mean(region_stds_result):.4f}")

    hotspots_per_region = []
    for r in range(num_regions):
        row = r // num_regions_w
        col = r % num_regions_w
        region_hotspots = np.sum(is_hotspot_result[
            row*R:(row+1)*R,
            col*C:(col+1)*C
        ])
        hotspots_per_region.append((r, row, col, region_hotspots))

    hotspots_per_region.sort(key=lambda x: x[3], reverse=True)

    print(f"\nTop 5 regiona po broju žarišta:")
    for i, (reg_id, row, col, count) in enumerate(hotspots_per_region[:5]):
        print(f"  {i+1}. Region ({row},{col}): {count} žarišta, "
              f"mean={region_means_result[reg_id]:.2f}, "
              f"std={region_stds_result[reg_id]:.2f}")

    return (danger_count_result, region_means_result, region_stds_result,
            is_hotspot_result, cell_type_host)

# ============================================================================
# BONUS - Inicijalizacija sa tipovima regiona
# ============================================================================

def initialize_grid_with_regions(H, W, R, C, region_type_host):
    """
    Inicijalizuje mrežu sa izvorima/čistačima koji zavise od tipa regiona.

    region_type_host: vektor dužine num_regions (uint8) koji daje tip regiona.

    Returns:
        conc: float32 (H,W)
        cell_type: uint8 (H,W)
    """
    conc = np.zeros((H, W), dtype=np.float32)
    cell_type = np.zeros((H, W), dtype=np.uint8)

    num_regions_h = H // R
    num_regions_w = W // C

    np.random.seed(42)

    print("\nPozicije izvora i čistača po regionima:")
    for reg_row in range(num_regions_h):
        for reg_col in range(num_regions_w):
            region_id = reg_row * num_regions_w + reg_col
            reg_type = int(region_type_host[region_id])

            # Različite konfiguracije po tipu regiona
            if reg_type == 0:
                # Normalni region - povremeno 1 izvor
                if np.random.rand() < 0.3:
                    i = reg_row * R + np.random.randint(0, R)
                    j = reg_col * C + np.random.randint(0, C)
                    cell_type[i, j] = 1
                    print(f"  Region {region_id} (tip {reg_type}): Izvor na ({i},{j})")

            elif reg_type == 1:
                # Industrijski region - 2 izvora
                for _ in range(2):
                    i = reg_row * R + np.random.randint(0, R)
                    j = reg_col * C + np.random.randint(0, C)
                    cell_type[i, j] = 1
                print(f"  Region {region_id} (tip {reg_type}): Industrijski, 2 izvora")

            elif reg_type == 2:
                # Zeleni region - 2 čistača
                for _ in range(2):
                    i = reg_row * R + np.random.randint(0, R)
                    j = reg_col * C + np.random.randint(0, C)
                    if cell_type[i, j] != 1:
                        cell_type[i, j] = 2
                print(f"  Region {region_id} (tip {reg_type}): Zeleni, 2 čistača")

            else:
                print(f"  Region {region_id} (tip {reg_type}): Nepoznat tip - bez posebne konfiguracije")

    return conc, cell_type

# ============================================================================
# BONUS - Simulacija sa tipovima regiona + constant memory
# ============================================================================

def run_bonus_simulation(H, W, R, C, T, decay, source_value, absorb_value,
                         region_profiles=None,
                         region_type_host=None):
    """
    BONUS: Iterativna analiza rizika unutar regiona:
    - Svaki region ima tip (region_type_host)
    - Tip mapira na profile (danger_threshold, alpha) u constant memory
    - count_danger_kernel_typed koristi region-specific threshold
    - region_hotspot_stats_kernel_typed koristi region-specific alpha

    Returns:
        danger_count, region_means, region_stds, is_hotspot, cell_type, region_type_host, region_type_matrix, exec_time
    """
    print(f"\n{'='*60}")
    print("BONUS ZADATAK: Iterativna analiza rizika sa tipovima regiona")
    print(f"{'='*60}")

    assert H % R == 0 and W % C == 0, "Dimenzije moraju biti deljive sa R i C"
    assert R * C <= 1024, f"Region {R}x{C}={R*C} prelazi max block size 1024!"

    num_regions_h = H // R
    num_regions_w = W // C
    num_regions = num_regions_h * num_regions_w

    # Default profili ako nisu dati
    if region_profiles is None:
        region_profiles = [
            {"danger_threshold": 0.3, "alpha": 1.0},  # Tip 0: Normalni
            {"danger_threshold": 0.2, "alpha": 1.5},  # Tip 1: Industrijski
            {"danger_threshold": 0.5, "alpha": 0.5},  # Tip 2: Zeleni
        ]

    print("\nProfili regiona:")
    for i, p in enumerate(region_profiles):
        if isinstance(p, dict):
            print(f"  Tip {i}: prag={p['danger_threshold']}, alpha={p['alpha']}")
        else:
            print(f"  Tip {i}: prag={p[0]}, alpha={p[1]}")

    # Default mapa tipova regiona ako nije data
    if region_type_host is None:
        region_type_host = np.zeros(num_regions, dtype=np.uint8)

        # Primjer raspodele:
        # Centar = industrijski (tip 1)
        # Ivice = zeleni (tip 2)
        # Ostalo = normalni (tip 0)
        for reg_row in range(num_regions_h):
            for reg_col in range(num_regions_w):
                region_id = reg_row * num_regions_w + reg_col
                center_dist = abs(reg_row - num_regions_h // 2) + abs(reg_col - num_regions_w // 2)

                if center_dist <= 1:
                    region_type_host[region_id] = 1
                elif reg_row == 0 or reg_row == num_regions_h - 1 or reg_col == 0 or reg_col == num_regions_w - 1:
                    region_type_host[region_id] = 2
                else:
                    region_type_host[region_id] = 0

    assert region_type_host.size == num_regions, "region_type_host mora imati tačno num_regions elemenata"
    assert int(region_type_host.max()) < len(region_profiles), "region_type sadrži tip koji nema profile!"
    assert len(region_profiles) <= 10, "MAX_TYPES u CUDA je 10 (možeš povećati u kernels.cu ako treba)"

    region_type_matrix = region_type_host.reshape(num_regions_h, num_regions_w)
    print("\nRaspodela tipova regiona:")
    print(region_type_matrix)

    # Inicijalizuj grid sa tipovima regiona
    conc_host, cell_type_host = initialize_grid_with_regions(H, W, R, C, region_type_host)

    danger_count_host = np.zeros((H, W), dtype=np.int32)
    region_means_host = np.zeros(num_regions, dtype=np.float32)
    region_stds_host = np.zeros(num_regions, dtype=np.float32)
    is_hotspot_host = np.zeros((H, W), dtype=np.uint8)

    # GPU alokacija
    conc_gpu = cuda.mem_alloc(conc_host.nbytes)
    conc_temp_gpu = cuda.mem_alloc(conc_host.nbytes)
    cell_type_gpu = cuda.mem_alloc(cell_type_host.nbytes)
    danger_count_gpu = cuda.mem_alloc(danger_count_host.nbytes)
    region_type_gpu = cuda.mem_alloc(region_type_host.nbytes)
    region_means_gpu = cuda.mem_alloc(region_means_host.nbytes)
    region_stds_gpu = cuda.mem_alloc(region_stds_host.nbytes)
    is_hotspot_gpu = cuda.mem_alloc(is_hotspot_host.nbytes)

    # Kopiranje
    cuda.memcpy_htod(conc_gpu, conc_host)
    cuda.memcpy_htod(cell_type_gpu, cell_type_host)
    cuda.memcpy_htod(danger_count_gpu, danger_count_host)
    cuda.memcpy_htod(region_type_gpu, region_type_host)

    # Kerneli + constant upload
    mod = load_kernels()
    upload_region_profiles(mod, region_profiles, max_types=10)
    print("\n✓ Profili kopirani u constant memory (d_region_profiles)")

    kernels = get_kernels()
    diffusion_kernel = kernels["diffusion"]
    sources_kernel = kernels["sources"]
    count_danger_typed_kernel = kernels["count_danger_typed"]
    region_typed_kernel = kernels["region_typed"]

    # Dimenzije za diffusion i typed danger
    block_size = (16, 16, 1)
    grid_size = (
        (W + block_size[0] - 1) // block_size[0],
        (H + block_size[1] - 1) // block_size[1],
        1
    )

    progress_every = max(1, T // 10)

    print(f"\nPokrećem BONUS simulaciju sa {T} koraka...")
    cuda.Context.synchronize()
    start_time = time.perf_counter()

    for step in range(T):
        diffusion_kernel(
            conc_gpu, conc_temp_gpu,
            np.int32(H), np.int32(W),
            np.float32(decay),
            block=block_size, grid=grid_size
        )
        conc_gpu, conc_temp_gpu = conc_temp_gpu, conc_gpu

        sources_kernel(
            conc_gpu, cell_type_gpu,
            np.int32(H), np.int32(W),
            np.float32(source_value),
            np.float32(absorb_value),
            block=block_size, grid=grid_size
        )

        # Typed opasnost (region threshold)
        count_danger_typed_kernel(
            conc_gpu, danger_count_gpu,
            np.int32(H), np.int32(W),
            np.int32(R), np.int32(C),
            region_type_gpu,
            block=block_size, grid=grid_size
        )

        if (step + 1) % progress_every == 0:
            print(f"  Korak {step + 1}/{T}")

    print("\nAnaliziram regione sa prilagođenim parametrima (alpha po tipu)...")

    region_block_size = (C, R, 1)
    region_grid_size = (num_regions_w, num_regions_h, 1)
    shared_mem_size = R * C * (np.int32().nbytes + np.float32().nbytes)
    print(f"  Shared memory: {shared_mem_size} bytes")

    region_typed_kernel(
        danger_count_gpu,
        np.int32(H), np.int32(W),
        np.int32(R), np.int32(C),
        region_means_gpu,
        region_stds_gpu,
        is_hotspot_gpu,
        region_type_gpu,
        block=region_block_size,
        grid=region_grid_size,
        shared=shared_mem_size
    )

    cuda.Context.synchronize()
    end_time = time.perf_counter()
    exec_time = end_time - start_time

    # Copy back
    danger_count_result = np.empty_like(danger_count_host)
    region_means_result = np.empty_like(region_means_host)
    region_stds_result = np.empty_like(region_stds_host)
    is_hotspot_result = np.empty_like(is_hotspot_host)

    cuda.memcpy_dtoh(danger_count_result, danger_count_gpu)
    cuda.memcpy_dtoh(region_means_result, region_means_gpu)
    cuda.memcpy_dtoh(region_stds_result, region_stds_gpu)
    cuda.memcpy_dtoh(is_hotspot_result, is_hotspot_gpu)

    # Izvještaj
    print(f"\n{'='*60}")
    print("BONUS REZULTATI")
    print(f"{'='*60}")
    print(f"Vreme izvršavanja: {exec_time:.4f} sekundi")
    print(f"Ukupno žarišta: {np.sum(is_hotspot_result)}")

    print(f"\nStatistika po tipu regiona:")
    for reg_type in range(len(region_profiles)):
        regions_of_type = np.where(region_type_host == reg_type)[0]
        if len(regions_of_type) == 0:
            continue

        means = region_means_result[regions_of_type]
        stds = region_stds_result[regions_of_type]

        total_hotspots = 0
        for reg_id in regions_of_type:
            reg_row = reg_id // num_regions_w
            reg_col = reg_id % num_regions_w
            total_hotspots += np.sum(is_hotspot_result[
                reg_row*R:(reg_row+1)*R,
                reg_col*C:(reg_col+1)*C
            ])

        if isinstance(region_profiles[reg_type], dict):
            dt = region_profiles[reg_type]["danger_threshold"]
            a = region_profiles[reg_type]["alpha"]
        else:
            dt, a = region_profiles[reg_type][0], region_profiles[reg_type][1]

        print(f"\n  Tip {reg_type} ({len(regions_of_type)} regiona):")
        print(f"    Prag: {dt}, Alpha: {a}")
        print(f"    Prosečna srednja vrednost: {np.mean(means):.4f}")
        print(f"    Prosečna std devijacija: {np.mean(stds):.4f}")
        print(f"    Ukupno žarišta: {total_hotspots}")

    print(f"\n{'='*60}")
    print("Top 5 regiona po broju žarišta:")
    print(f"{'='*60}")

    hotspots_per_region = []
    for reg_id in range(num_regions):
        reg_row = reg_id // num_regions_w
        reg_col = reg_id % num_regions_w
        reg_type = int(region_type_host[reg_id])
        region_hotspots = np.sum(is_hotspot_result[
            reg_row*R:(reg_row+1)*R,
            reg_col*C:(reg_col+1)*C
        ])
        hotspots_per_region.append((reg_id, reg_row, reg_col, reg_type, region_hotspots))

    hotspots_per_region.sort(key=lambda x: x[4], reverse=True)

    for i, (reg_id, row, col, reg_type, count) in enumerate(hotspots_per_region[:5]):
        print(f"{i+1}. Region ({row},{col}) - Tip {reg_type}: {count} žarišta")
        print(f"   Mean={region_means_result[reg_id]:.2f}, Std={region_stds_result[reg_id]:.2f}")

    return (danger_count_result, region_means_result, region_stds_result,
            is_hotspot_result, cell_type_host, region_type_host, region_type_matrix, exec_time)

# ============================================================================
# Performanse i testiranje
# ============================================================================

def test_performance():
    """Testira performanse za različite veličine mreža"""
    print(f"\n{'='*60}")
    print(f"ZADATAK 1: Testiranje performansi")
    print(f"{'='*60}")

    sizes = [(10, 10), (100, 100), (500, 500)]
    steps = [100, 100, 100]

    results = []

    for (H, W), T in zip(sizes, steps):
        _, _, exec_time = run_diffusion_simulation(
            H, W, T,
            decay=0.01,
            source_value=1.0,
            absorb_value=0.1,
            num_sources=3,
            num_cleaners=2,
            verbose=True
        )
        results.append((H, W, T, exec_time))

    print(f"\n{'='*60}")
    print(f"Sažetak performansi:")
    print(f"{'='*60}")
    print(f"{'Dimenzije':<15} {'Koraci':<10} {'Vreme (s)':<15} {'Vreme/korak (ms)':<20}")
    print(f"{'-'*60}")
    for H, W, T, t in results:
        print(f"{f'{H}x{W}':<15} {T:<10} {t:<15.4f} {1000*t/T:<20.4f}")

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("CUDA Projekat - Simulacija širenja zagađenja")
    print("Zadaci 1, 2, 3 + BONUS (integrisano)")
    print("="*60)

    # Task 1: performanse
    test_performance()

    # Task 1: primjer 
    print("\n\nPrimjer simulacije za vizualizaciju (Task 1)...")
    conc, cell_type, _ = run_diffusion_simulation(
        H=100, W=100, T=200,
        decay=0.01,
        source_value=1.0,
        absorb_value=0.1,
        num_sources=3,
        num_cleaners=2,
        verbose=True
    )

    # Task 2: praćenje rizika 
    conc, cell_type, danger_count, num_dangerous = run_risk_tracking_simulation(
        H=100, W=100, T=200,
        decay=0.01,
        source_value=1.0,
        absorb_value=0.1,
        danger_threshold=0.3,
        num_sources=3,
        num_cleaners=2
    )

    # Task 3: analiza regiona
    danger_count, means, stds, hotspots, cell_type = run_region_analysis(
        H=100, W=100, R=10, C=10, T=200,
        decay=0.01,
        source_value=1.0,
        absorb_value=0.1,
        danger_threshold=0.3,
        alpha=1.0,
        num_sources=3,
        num_cleaners=2
    )

    # BONUS: typed profili + tipovi regiona
    bonus_results = run_bonus_simulation(
        H=100, W=100,
        R=10, C=10,
        T=200,
        decay=0.01,
        source_value=1.0,
        absorb_value=0.1
    )

    danger_count_b, means_b, stds_b, hotspots_b, cell_type_b, region_type_b, region_matrix_b, exec_time_b = bonus_results

    print("\n" + "="*60)
    print("Svi zadaci završeni! (1, 2, 3 + BONUS)")
    print("="*60)