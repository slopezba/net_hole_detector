# net_hole_detector — ROS 2 Humble

Rama `ros2` del detector original de ROS 1 Noetic. Usa directamente los pesos
incluidos en `weights/`: `yolov8_hole_detector_5_best.pt` (por defecto) y
`yolov8_hole_detector_10_best.pt`. No necesita Rust ni convertir a ONNX.
La rama `main` conserva la implementación de ROS 1.

Un único nodo `rclpy` ejecuta YOLO, estima la escala con los blobs de la red y
proyecta las detecciones en el frame óptico. Inferencia, escala y proyección usan
la misma imagen; no se reutiliza profundidad de imágenes anteriores. El filtro
por periodo se aplica antes de procesar la imagen y respeta `use_sim_time`.

## Dependencias

Usar Python 3.10 de ROS 2 Humble. No utilizar el antiguo entorno Conda de Noetic.
Desde la raíz del workspace:

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src/net_hole_detector --ignore-src -r -y
python3 -m pip install -r src/net_hole_detector/requirements.txt
```

`requirements.txt` mantiene Ultralytics 8.3.236, la versión del entorno original,
y NumPy < 2 para compatibilidad con el binario de `cv_bridge` de Humble.
PyTorch se instala como dependencia de Ultralytics. Para GPU, se necesita una
instalación de PyTorch compatible con la GPU/CUDA del equipo; el valor por
defecto `device:=cpu` funciona sin CUDA.

## Compilación (a ejecutar por el usuario)

```bash
cd /home/salva/sura_ws_meta
source /opt/ros/humble/setup.bash
colcon build --packages-select net_hole_detector
source install/setup.bash
```

La ruta anterior es la raíz indicada por las instrucciones del workspace.
Si tu checkout está en `/home/cirtesu/sura_new_ws`, usa esa raíz en el `cd`.

## Lanzar con cirtesub

Con las cámaras ya lanzadas mediante el bringup de `cirtesub`:

```bash
ros2 launch net_hole_detector net_hole_detector.launch.py
```

Valores por defecto para la cámara de muñeca derecha de la escena lowpoly/red:

- Imagen: `/cirtesub/wrist_right_camera/camera/image_color`.
- CameraInfo: `/cirtesub/wrist_right_camera/camera/camera_info`.
- Namespace de salida: `/cirtesub/net_hole_detector`.
- Reloj de sistema: `use_sim_time:=false`; usa `true` solo si el simulador publica `/clock`.
- Pesos: `weights/yolov8_hole_detector_5_best.pt` instalados con el paquete.

La muñeca derecha publica directamente desde Stonefish; no depende de activar
`right_camera` en `sura_cameras` (esa es otra cámara). En la escena estándar
`cirtesub_alpha.scn`, usa estos argumentos en lugar de los valores lowpoly/red:
`image_topic:=/cirtesub/stonefish/wrist_right_camera/image_color`
y `camera_info_topic:=/cirtesub/stonefish/wrist_right_camera/camera_info`.

En el robot real:

```bash
ros2 launch net_hole_detector net_hole_detector.launch.py use_sim_time:=false
```

Para otra cámara, cambia ambos topics y, si ejecutas varias instancias, su namespace:

```bash
ros2 launch net_hole_detector net_hole_detector.launch.py \
  namespace:=/cirtesub/net_hole_front \
  image_topic:=/cirtesub/front_camera/camera/image_raw \
  camera_info_topic:=/cirtesub/front_camera/camera/camera_info \
  use_sim_time:=false
```

Esa cámara debe estar activada en el bringup. `front_camera` y `right_camera`
están actualmente desactivadas en `cirtesub_description`.

Para imágenes comprimidas, añade `image_transport:=compressed` y proporciona
`image_topic` **sin** `/compressed`; el nodo añade el sufijo.
Para el segundo modelo: `model_path:=weights/yolov8_hole_detector_10_best.pt`.
Las rutas relativas del modelo se resuelven respecto al share instalado del paquete.
Para GPU: `device:=0`. Para imágenes rectificadas: `is_rectified:=true`.
`ros2 launch net_hole_detector net_hole_detector.launch.py --show-args` muestra
los argumentos disponibles.

## Topics y mensajes

Todos los topics de salida son relativos al namespace elegido. Se mantienen los
campos originales; `Header` se adapta a `std_msgs/Header` de ROS 2.

| Topic relativo | Tipo | Datos |
| --- | --- | --- |
| `detections` | `net_hole_detector/msg/BoundingBoxArray` | `header`, `boxes`: `class_id`, `score`, centros `x,y` y tamaños `w,h` normalizados |
| `detections_3d` | `net_hole_detector/msg/Detection3DArray` | `header`, `detections`: `class_id`, `score`, `x,y,z,width,height` en metros |
| `selected_pose` | `geometry_msgs/msg/PoseStamped` | Una única pose elegida por confianza y cercanía, con orientación fija, en `world_ned` |
| `net_stats` | `net_hole_detector/msg/NetStats` | `header`, `scale_m_per_px`, `median_hole_area_px`, `median_hole_area_m2` |
| `image_processed` | `sensor_msgs/msg/Image` | Imagen de entrada tras CLAHE opcional |
| `debug_image` | `sensor_msgs/msg/Image` | Cajas y confianza de YOLO |
| `blobs/binary` | `sensor_msgs/msg/Image` | Máscara de blobs válidos |
| `blobs/overlay` | `sensor_msgs/msg/Image` | Contornos sobre la imagen |
| `net_mask_yolo_fused` | `sensor_msgs/msg/Image` | Blobs cuyo centro está dentro de las cajas |

Las imágenes de depuración solo se publican cuando hay suscriptores. Todos los
mensajes conservan el timestamp de la imagen. Los suscriptores de cámara usan
QoS de sensor (best effort), compatible también con cámaras reliable.

`selected_pose` sustituye a `poses_3d`: no se publica ningún `PoseArray`.
La posición se transforma mediante TF a `world_ned` al instante de la imagen;
`target_frame` permite cambiar la referencia. En RViz usa un display `Pose`
y `Fixed Frame: world_ned`.

La orientación es fija respecto a `target_frame` (`world_ned` por defecto):

- Eje X de la pose hacia −X de `world_ned`.
- Eje Y de la pose hacia −Y de `world_ned`.
- Eje Z de la pose hacia +Z de `world_ned`.

Quaternion `(x=0, y=0, z=1, w=0)`. Se asigna después de transformar
la posición para que no cambie al girar la cámara o la muñeca. Solo se actualiza
la posición de la detección seleccionada. No se estima una normal de superficie
ni se necesita el nodo FFT de `net_perception`.

Sin detecciones o sin TF válida no se publica una pose nueva. `PoseStamped`
no tiene una representación vacía: los consumidores deben comprobar el timestamp
para descartar una pose anterior cuando se pierde la red. Los mensajes detallados
2D y 3D siguen disponibles para diagnóstico.

### Selección por confianza y cercanía

Solo se selecciona entre las detecciones 3D válidas de la imagen (hasta
`max_detections`, 5 por defecto). La distancia es euclídea desde el centro óptico
de la cámara, no desde el origen de `world_ned`.

```text
w = confidence_weight_percent / 100
cercanía = 1 / (1 + distancia_m / distance_scale_m)
puntuación = w * confianza_YOLO + (1 - w) * cercanía
```

Se publica únicamente la detección de mayor puntuación. En empates se prioriza
mayor confianza, después menor distancia y por último el orden de entrada.
`distance_scale_m` es positivo y vale 1 m por defecto: a esa distancia la
cercanía vale 0.5. No es una probabilidad ni un umbral mínimo de confianza.

- `confidence_weight_percent:=100.0`: prioriza confianza.
- `confidence_weight_percent:=0.0`: prioriza la más cercana.
- `confidence_weight_percent:=70.0`: 70 % confianza y 30 % cercanía.
- Valor inicial: 50 % para cada criterio.

```bash
ros2 launch net_hole_detector net_hole_detector.launch.py \
  confidence_weight_percent:=70.0 \
  mesh_cell_size_m:=0.015 \
  use_sim_time:=false
```

```bash
ros2 topic echo /cirtesub/net_hole_detector/detections
ros2 topic echo /cirtesub/net_hole_detector/detections_3d
ros2 topic echo /cirtesub/net_hole_detector/selected_pose
ros2 topic echo /cirtesub/net_hole_detector/net_stats
```

## Calibración y escala

`config/net_hole_detector.yaml` contiene los ajustes ROS 2. Para cargar otro
archivo, usa `params_file:=/ruta/config.yaml`.

**Ajusta `mesh_cell_size_m` al lado real de las celdas de tu red.** Se conserva
el valor original de 0.015 m. La escala se calcula como
`sqrt(area_real) / mediana(sqrt(area_blob_px))` y Z como `fx * escala`.
La estimación supone una red aproximadamente frontal a la cámara.

La calibración se recibe por CameraInfo; debe corresponder a la resolución de
la imagen. Usa K para imagen raw y P para rectificada. Los centros raw se
corrigen con la distorsión antes de proyectarlos; las dimensiones mantienen la
aproximación pinhole del detector original. No se usa por defecto la calibración
de la cámara de Girona incluida en `config/right_laser.yaml`.
Puede indicarse un YAML estándar de calibración mediante `calibration_file` en
el archivo de parámetros. CameraInfo sobrescribe esa calibración de respaldo.

Sin calibración válida, con resolución incompatible o sin escala de red, se
publican cajas 2D y un array 3D vacío. Sin blobs válidos no se publica `net_stats`.
El frame 3D se toma de la imagen. `camera_frame` permite corregir su etiqueta,
pero no transforma coordenadas: debe seguir siendo el frame óptico de la cámara.

CLAHE está desactivado por defecto, como en el antiguo `system.launch`.
Para activarlo cambia `use_clahe` en el YAML. El nuevo lanzamiento sustituye los
launches XML y los nodos separados de Noetic; no se utiliza `rospy` ni `catkin`.

## Comprobaciones sin compilar

```bash
source /opt/ros/humble/setup.bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest src/net_hole_detector/test -q -p no:cacheprovider
```

Las pruebas verifican geometría, calibración ROS 2, ausencia de blobs y que nunca
se reutilice Z de otra imagen. En la prueba del pipeline se sustituyen inferencia
y mensajes generados; no valida el rendimiento de los pesos ni el transporte ROS.
Las pruebas también comprueban selección ponderada y orientación fija pese al
movimiento de la cámara. La inferencia real y el lanzamiento deben comprobarse
con PyTorch y el paquete compilado.
