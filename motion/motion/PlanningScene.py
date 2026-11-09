"""
Add or remove boxes to the planning scene dynamically, at any location.
Attach and detach collision objects to the robot's end-effector.
Load a planning scene from parameters that specify the locations and sizes of objects.
"""

from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from moveit_msgs.msg import PlanningScene as PS
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive


class PlanningScene:
    def __init__(self, node: Node):
        self.node = node
        self.ps = self.node.create_publisher(PS, '/planning_scene', 10)

        self.frame = 'base'
        self.attach_link = 'fer_hand'
        self.touch_links = ['fer_hand', 'fer_leftfinger', 'fer_rightfinger']

    def make_box(self, name, pos, size, operation):
        """
        desc.

        Args:
            name (string)
            pos (float[3])
            size (float[3])
            operation (CollisionObject.ADD or CollisionObject.REMOVE)

        Returns:
            box (moveit_msgs/CollisionObject)
        """
        box = CollisionObject()
        box.id = name
        box.header.frame_id = self.frame

        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = pos
        pose.orientation.w = 1.0

        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = size

        box.primitives.append(prim)
        box.primitive_poses.append(pose)
        box.operation = operation
        return box

    def add_box(self, name, pos, size):
        """
        desc.

        Args:
            name (string)
            pos (float[3])
            size (float[3])
        """
        scene = PS()
        scene.is_diff = True
        scene.world.collision_objects.append(self.make_box(name, pos, size, CollisionObject.ADD))
        self.ps.publish(scene)

    def remove_box(self, name):
        """
        desc.

        Args:
            name (string)
        """
        box = CollisionObject()
        box.id = name
        box.header.frame_id = self.frame
        box.operation = CollisionObject.REMOVE

        scene = PS()
        scene.is_diff = True
        scene.world.collision_objects.append(box)
        self.ps.publish(scene)

    def attach(self, name, link=None, touch_links=None):
        """
        desc.

        Args:
            name (string)
            link (string)
            touch_link (string[])
        """
        box = AttachedCollisionObject()
        if link is None:
            box.link_name = self.attach_link
        else:
            box.link_name = link
        box.object.id = name
        box.object.operation = CollisionObject.ADD
        if touch_links is None:
            box.touch_links = self.touch_links
        else:
            box.touch_links = touch_links

        scene = PS()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(box)
        self.ps.publish(scene)

    def detach(self, name, link=None):
        """
        desc.

        Args:
            name (string)
            link (string)
        """
        box = AttachedCollisionObject()
        if link is None:
            box.link_name = self.attach_link
        else:
            box.link_name = link
        box.object.id = name
        box.object.operation = CollisionObject.REMOVE

        scene = PS()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(box)
        self.ps.publish(scene)

    def load(self, obj):
        """
        desc.

        Args:
            obj (dict[]): 'name' (string), 'position' (float[3]), 'size' (float[3])
        """
        for box in obj:
            self.add_box(box['name'], box['position'], box['size'])
