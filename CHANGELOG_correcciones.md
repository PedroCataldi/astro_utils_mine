# Correcciones (diciembre 2026)

Basadas en `Reporte_errores_astro_utils.md`. Probadas con datos sintéticos de parámetros conocidos.

## function_coord.py
- `shrinking_sphere`: re-centra en cada iteración y mide r desde el centro actual (antes medía desde el origen; con coordenadas absolutas devolvía el CM global). Nuevo argumento opcional `center0`. Misma firma y salida.
- `shrinking_sphere_old`: `vxpristar` se tomaba de las posiciones; `vxsh, vysh, vzsh` no se recortaban en el loop.
- `shape_halo_vector` / `shape_halo_ep`: `nbin`/`r3D_ord` indefinidos; autovectores por columnas; iteración en el sistema de ejes principales (nueva función interna `_shape_iter`); ya no requiere arrays ordenados por r. En `shape_halo_ep`: elipticidad y prolaticidad con `/(2L)`, fuera del loop; nuevos argumentos opcionales `mass` y `return_ratios` (devuelve también b/a y c/a). Misma firma y salida por defecto.
- `velocity_dispersion`: se define `rotrs`; sigma 1D = sigma/sqrt(3); compatible con pandas recientes.
- `profile_r_mass`: bines con log10 (antes ln + logspace).
- `epsilon`: `vec3_module` reemplazado por la norma.
- `NFW(x, rs, dc, rho_c=None)`: usa `rho_c` o la variable de módulo `rho_crit` (definir `fc.rho_crit = ...`). Nueva `make_NFW(rho_c)` para `curve_fit`.
- `einas`: imports de `math` y `scipy.special` (alias `ssp`).

## spherical_coord.py
- `cartesian_to_spherical`: `v_th` y `v_p` ahora son velocidades lineales en km/s (antes dθ/dt y dφ/dt).
- `get_rotation_matrix`: sin NaN cuando L es paralelo o antiparalelo a z.

## utils_astro.py
- Imports faltantes: `pandas`, `warnings`, `LineCollection`.

## function_plot.py
- `r'$\Sigma$'` (SyntaxWarning).

## IllustrisTNG_functions/Get_Particles_snap.py
- `snap_phy_subhalo`: término de Hubble `pos*adot/aexp` = H(z) r (antes `pos*adot/hh`, ×a/h de más). Nuevos argumentos opcionales: `center`, `box_size` (envoltura periódica) y `remove_wind=True` (descarta vientos de PartType4).
- `extract_fuzz_particles_with_subindex`: importa `snapPath`, `getNumPart`; usa `snap_number` en vez de 99.
- `merge_fuzz_tables`: busca `Radial_Fuzz_*` (los nombres que escribe la extracción).
- `plot_merged_particles`: máscaras con `subindex == 1 / 2`.

## WorkShop scripts (2_, 3_, 4_)
- Masa de DM `* 1e10 / hh`; `Group_R_Crit200 * aexp / hh`; término de Hubble del centro y de las partículas corregido.
- Las salidas guardadas en los notebooks son de antes de la corrección: hay que re-ejecutarlos.

## Sin cambiar (a revisar)
- `Moster2018`: verificar los parámetros contra Moster+2018.
- `epsilon`: con el tensor ponderado por 1/r, `I1+I2-I3` puede ser negativo en algunos bines (sqrt de negativo → NaN).
