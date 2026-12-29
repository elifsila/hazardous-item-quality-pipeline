# Gas Cylinder Annotation Guidelines

**Task:** Single-class object detection · **Class:** `gas_cylinder` · **Class ID:** `0`

### 1. Class scope

- **Include:** Recognizable portable gas cylinders (LPG/propane, oxygen, argon, nitrogen, compressed breathing air and similar gases), regardless of size, material, colour, orientation or apparent fill state. Include empty, rusty, dented or damaged cylinders if their identity remains clear. Do not infer whether a container is pressurized from its appearance.
- **Exclude:** Fire extinguishers (separate hazard category in this prototype), aerosol cans, ordinary metal drums, pipes, shock absorbers, fixed storage tanks and disconnected valves or unidentifiable fragments. Do not label printed pictures, illustrations or reflections of cylinders.

### 2. Bounding box rules

- Draw one tight, axis-aligned rectangular box per identifiable cylinder, including its visible body and attached valve, protective collar, integral handle or foot ring.
- Exclude external hoses, detachable regulators, racks, straps, people and shadows from the box extent. Incidental background inside the rectangle is acceptable.
- Label each instance separately, even when cylinders overlap. Do not use a group box. For fallen or tilted cylinders, use the same axis-aligned rectangle.

### 3. Edge cases

| Situation | Annotation decision |
| --- | --- |
| Partial occlusion | If identifiable, enclose the visible extent of the cylinder, including separated visible portions; do not estimate hidden boundaries. |
| Cut off by image edge | Box only the in-frame visible extent; never extend coordinates outside the image. |
| Small or distant object | Label if identifiable at native image resolution. Flag bounding boxes covering less than 0.1% of the image area for review; do not automatically discard them. |
| Rusted, crushed or damaged | Include if still recognizable as a gas cylinder; exclude clearly detached, unidentifiable fragments. |
| Ambiguous object | Flag the image and object location for review. Resolve before inclusion in either split; do not silently treat an unresolved candidate as a negative. |
| No visible target | Mark as a confirmed negative after checking the whole image; use an empty YOLO label file. |

### 4. Output format

Export one UTF-8 `.txt` file per image with the same filename stem. Each object occupies one line:

```text
0 <x_center> <y_center> <width> <height>
```

Normalize coordinates by image width and height, respectively. All coordinates must be finite and within [0, 1]; width and height must be positive, and box edges must remain inside the image. Use the delivered image dimensions.

### 5. Quality assurance

Pilot-label five diverse images, including a negative and a difficult case, then refine and freeze these rules. Review every image for missed objects, incorrect classes, loose boxes, duplicate boxes and correct negatives. Resolve review flags before export. Run automated dataset validation after conversion and train/validation splitting. Record ambiguous cases in a review log, including the image ID, object location, reason for uncertainty, and final decision.
