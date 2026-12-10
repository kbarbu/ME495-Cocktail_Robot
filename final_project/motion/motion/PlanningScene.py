from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from moveit_msgs.msg import PlanningScene as PS
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive


class PlanningScene:
    """
    Publish changes to the MoveIt planning scene.

    Add or remove boxes to the planning scene dynamically, at any location.
    Attach and detach collision objects to the robot's end-effector.
    Load a planning scene from parameters that specify the locations and sizes of objects.
    """

    def __init__(self, node: Node):
        """
        Set up the class with the publisher.

        Args:
        ----
        node (rclpy.node.Node): the shared user node

        """
        self.node = node
        self.ps = self.node.create_publisher(PS, '/planning_scene', 10)

        self.frame = 'base'
        self.attach_link = 'fer_hand'
        self.touch_links = ['fer_hand', 'fer_leftfinger', 'fer_rightfinger']

    def make_box(self, name, pos, size, operation):
        """
        Build a box Collision Object based on the parameters.

        Args:
        ----
        name (string): unique id of the created box
        pos (float[3]): x, y, z position of the center of the box in meters
        size (float[3]): x, y, z size of the box in meters
        operation (CollisionObject.ADD or CollisionObject.REMOVE): add or remove box

        Returns
        -------
            box (moveit_msgs/CollisionObject) a message about the box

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

    def make_bottle(self, name, pos, size, operation):
        """
        Build a box Collision Object based on the parameters.

        Args:
        ----
        name (string): unique id of the created box
        pos (float[3]): x, y, z position of the center of the box in meters
        size (float[3]): x, y, z size of the box in meters
        operation (CollisionObject.ADD or CollisionObject.REMOVE): add or remove box

        Returns
        -------
            box (moveit_msgs/CollisionObject) a message about the box

        """
        bottle = CollisionObject()
        bottle.id = name
        bottle.header.frame_id = self.frame

        box_pose = Pose()
        box_pose.position.x, box_pose.position.y, box_pose.position.z = pos
        box_pose.orientation.w = 1.0

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = size

        cylinder = SolidPrimitive()
        cylinder.type = SolidPrimitive.CYLINDER
        height = 0.34
        radius = 0.085/2
        cylinder.dimensions = [height, radius]

        # lip = SolidPrimitive()
        # lip.type = SolidPrimitive.BOX
        # lip.dimensions = [size[0],size[1]+0.0762,0.00635]

        # lip_pose = Pose()
        # lip_pose.position.x, lip_pose.position.y, lip_pose.position.z = pos
        # lip_pose.position.z = lip_pose.position.z - 0.03 # shift under box
        # lip_pose.orientation.w = 1.0

        cylinder_pose = Pose()
        cylinder_pose.position.x, cylinder_pose.position.y, cylinder_pose.position.z = pos
        offset_box_to_cyl = 0.02  # dist from center of box to cylinder
        cylinder_pose.position.y = cylinder_pose.position.y + offset_box_to_cyl + radius
        offset_table_to_box = 0.102  # dist from table to center of box
        cylinder_pose.position.z = cylinder_pose.position.z + height/2 - offset_table_to_box
        cylinder_pose.orientation.w = 1.0

        bottle.primitives.append(box)
        bottle.primitives.append(cylinder)
        # bottle.primitives.append(lip)
        bottle.primitive_poses.append(box_pose)
        bottle.primitive_poses.append(cylinder_pose)
        # bottle.primitive_poses.append(lip_pose)
        bottle.operation = operation
        return bottle

    def make_cup(self, name, pos, size, operation):
        """
        Build a box Collision Object based on the parameters.

        Args:
        ----
        name (string): unique id of the created box
        pos (float[3]): x, y, z position of the center of the box in meters
        size (float[3]): x, y, z size of the box in meters
        operation (CollisionObject.ADD or CollisionObject.REMOVE): add or remove box

        Returns
        -------
            box (moveit_msgs/CollisionObject) a message about the box

        """
        cup = CollisionObject()
        cup.id = name
        cup.header.frame_id = self.frame

        cylinder = SolidPrimitive()
        cylinder.type = SolidPrimitive.CYLINDER
        height = 0.095
        radius = 0.09/2
        cylinder.dimensions = [height, radius]

        cylinder_pose = Pose()
        cylinder_pose.position.x, cylinder_pose.position.y, cylinder_pose.position.z = pos
        cylinder_pose.position.z = cylinder_pose.position.z - height/2
        cylinder_pose.orientation.w = 1.0

        cup.primitives.append(cylinder)
        cup.primitive_poses.append(cylinder_pose)
        cup.operation = operation
        return cup

    def add_box(self, name, pos, size):
        """
        Add a box to the planning scene.

        Args:
        ----
        name (string): unique id of the box
        pos (float[3]): x, y, z position of the center of the box in meters
        size (float[3]): x, y, z size of the box in meters

        """
        scene = PS()
        scene.is_diff = True
        scene.world.collision_objects.append(self.make_box(name, pos, size, CollisionObject.ADD))
        self.ps.publish(scene)

    def add_bottle(self, name, pos, size):
        """
        Add a box to the planning scene.

        Args:
        ----
        name (string): unique id of the box
        pos (float[3]): x, y, z position of the center of the box in meters
        size (float[3]): x, y, z size of the box in meters

        """
        scene = PS()
        scene.is_diff = True
        scene.world.collision_objects.append(
            self.make_bottle(name, pos, size, CollisionObject.ADD))
        self.ps.publish(scene)

    def add_cup(self, name, pos, size):
        """
        Add a box to the planning scene.

        Args:
        ----
        name (string): unique id of the box
        pos (float[3]): x, y, z position of the center of the box in meters
        size (float[3]): x, y, z size of the box in meters

        """
        scene = PS()
        scene.is_diff = True
        scene.world.collision_objects.append(self.make_cup(name, pos, size, CollisionObject.ADD))
        self.ps.publish(scene)

    def remove_box(self, name):  # remove bottle
        """
        Remove a box from the planning scene.

        Args:
        ----
        name (string): unique id of the box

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
        Attach a Collision object to a link.

        Args:
        ----
        name (string): unique id of the box
        link (string): link to attach the object to
        touch_links (string[]): links the object might touch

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
        Detach a Collision object from a link.

        Args:
        ----
        name (string): unique id of the box
        link (string): link the object is attached to currently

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

    def load(self, obj_dict):
        """
        Load a set of boxes into the planning scene from a dictionary.

        Args:
        ----
        obj_dict (dict[]): 'name' (string), 'position' (float[3]), 'size' (float[3]): dictionary

        """
        for obj in obj_dict:
            if obj['type'] == 'box':
                self.add_box(obj['name'], obj['position'], obj['size'])
            elif obj['type'] == 'bottle':
                self.add_bottle(obj['name'], obj['position'], obj['size'])
            elif obj['type'] == 'cup':
                self.add_cup(obj['name'], obj['position'], obj['size'])
