"""从本地 6FB 参考模型生成纯力矩臂及分块圆孔，单位 m, kg, s。"""

import math
import xml.etree.ElementTree as ET

from settings import CONFIG, TASK, ROOT

ASSETS = ROOT / "assets"
SCENE = CONFIG["scene"]


def numbers(values):
    return " ".join(f"{v:.12g}" for v in values)


def build(n=SCENE["hole_facets"], folder=ASSETS):
    arm = ET.parse(ASSETS / "reference/rml63_dynamics.xml").getroot()
    arm.set("model", "RealMan RML63II-6FB")
    arm.find("compiler").set("meshdir", "meshes")
    arm.find("option").attrib.update(
        cone="elliptic",
        **{key: str(SCENE[key]) for key in ["timestep", "impratio", "tolerance", "iterations"]},
    )
    arm.remove(arm.find("keyframe"))
    actuators = arm.find("actuator")
    actuators.clear()
    # 机械臂保留自碰撞和原阻尼。末轴的 CAD 转动惯量很小，加入折算电机惯量。
    for i, joint in enumerate(arm.iter("joint")):
        joint.set("armature", str(SCENE["armature"][i]))
        limit = joint.get("actuatorfrcrange")
        ET.SubElement(
            actuators,
            "motor",
            name=f"motor_{i+1}",
            joint=joint.get("name"),
            gear="1",
            ctrlrange=limit,
            forcerange=limit,
        )
    for geom in arm.iter("geom"):
        if geom.get("name").endswith("_visual"):
            geom.set(
                "rgba",
                (
                    ".15 .32 .48 1"
                    if geom.get("mesh") in ("link_1", "link_3", "link_5")
                    else ".83 .86 .89 1"
                ),
            )
        else:
            geom.set("group", "3")
    # 刚性安装，传感器安装在工具子刚体。法兰到轴根留出 35 mm，避免与孔板干涉。
    wrist = arm.find(".//body[@name='link_6']")
    length, radius = SCENE["peg_length"], SCENE["peg_radius"]
    facets = SCENE["peg_facets"]
    holder = SCENE["holder_length"]
    tool = ET.SubElement(wrist, "body", name="tool")
    ET.SubElement(
        tool,
        "inertial",
        pos=numbers([0, 0, SCENE["tool_com_z"]]),
        mass=str(SCENE["tool_mass"]),
        diaginertia=numbers(SCENE["tool_inertia"]),
    )
    ET.SubElement(
        tool,
        "geom",
        name="holder",
        type="cylinder",
        pos=numbers([0, 0, holder / 2]),
        size=numbers([SCENE["holder_radius"], holder / 2]),
        rgba=".15 .18 .23 1",
    )
    ET.SubElement(
        tool,
        "geom",
        name="peg",
        pos=numbers([0, 0, holder + length / 2]),
        rgba=".95 .57 .12 1",
        type="mesh",
        mesh="shaft",
    )
    ET.SubElement(tool, "site", name="ft", size=".001", rgba="0 0 0 0")
    ET.SubElement(
        tool, "site", name="tcp", pos=numbers([0, 0, holder + length]), size=".001", rgba="0 0 0 0"
    )
    # 凸多面体轴避免圆柱与薄扇区的接触法向跳变。
    vertices = [
        (
            radius * math.cos(2 * i * math.pi / facets),
            radius * math.sin(2 * i * math.pi / facets),
            z,
        )
        for z in (-length / 2, length / 2)
        for i in range(facets)
    ]
    ET.SubElement(
        arm.find("asset"), "mesh", name="shaft", vertex=numbers(c for v in vertices for c in v)
    )
    arm.append(
        ET.fromstring(
            """<sensor><force site="ft" name="force"/>
                              <torque site="ft" name="torque"/></sensor>"""
        )
    )
    for i in range(6):
        ET.SubElement(arm.find("sensor"), "jointactuatorfrc", joint=f"joint_{i+1}")
    ET.indent(arm)
    ET.ElementTree(arm).write(folder / "robot.xml", encoding="unicode")

    # 等腰梯形棱柱内面到中心的距离为孔半径，孔口中心就是旋转中心。
    ring = ET.Element("mujoco")
    vertices = [
        (x, side * x * math.tan(math.pi / n), z)
        for x in (SCENE["hole_radius"], SCENE["hole_outer_radius"])
        for side in (-1, 1)
        for z in (0, -SCENE["hole_depth"])
    ]
    ET.SubElement(
        ET.SubElement(ring, "asset"),
        "mesh",
        name="sector",
        vertex=numbers(c for v in vertices for c in v),
    )
    hole = ET.SubElement(
        ET.SubElement(ring, "worldbody"),
        "body",
        name="hole",
        mocap="true",
        pos=numbers(TASK["nominal"]),
    )
    for i in range(n):
        ET.SubElement(
            hole,
            "geom",
            type="mesh",
            mesh="sector",
            euler=numbers([0, 0, 2 * math.pi * i / n]),
            rgba=".18 .52 .56 1",
            priority="1",
            friction=numbers(SCENE["friction"]),
            solref=numbers(SCENE["solref"]),
            solimp=numbers(SCENE["solimp"]),
        )
    ET.indent(ring)
    ET.ElementTree(ring).write(folder / "hole.xml", encoding="unicode")


if __name__ == "__main__":
    build()
