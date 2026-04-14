import numpy as np
from elastica.external_forces import NoForces
from elastica.joint import FreeJoint
from numba import njit
from elastica._linalg import _batch_norm
from elastica.contact_utils import _node_to_element_position,_elements_to_nodes_inplace
from collections import defaultdict

class VirtualMuscle:
    def __init__(
                self,
                passive_length,
                active_length,
                radius,
                passive_force,
                active_force,
                angle_vector=None,
                step_skip=1,
                rest_length_function=None,
                forcing_function=None
                ) -> None:
        self.radius = radius
        self.passive_length = passive_length
        self.volume = passive_length*np.pi*radius**2
        self.active_length = active_length
        self.passive_force = passive_force
        self.active_force = active_force
        if angle_vector is None:
            self.angle_vector = angle_vector
        else:
            self.angle_vector = angle_vector/np.linalg.norm(angle_vector)
        self.callback_dict = defaultdict(list)
        self.step_skip = step_skip
        self.current_step = 1
        if rest_length_function is None:
            self.rest_length_function = self.linear_interp #do linear interpolation between passive and active lengths by default
        else:
            self.rest_length_function = rest_length_function
        if forcing_function is None:
            self.forcing_function = self.linear_interp #do linear interpolation between passive and active forces by default
        else:
            self.forcing_function = forcing_function

    
    def __mul__(self,other):
        if isinstance(other,int):
            if other>0:
                return VirtualMuscle(self.passive_length,self.active_length,other*self.radius,lambda d:other*self.passive_force(d),lambda d:other*self.active_force(d),self.angle_vector,self.step_skip,self.rest_length_function,self.forcing_function)
            else:
                raise NotImplementedError("Must be a positive integer")
        else:
            raise NotImplementedError("Must be a positive integer")

    def __rmul__(self,other):
        if isinstance(other,int):
            if other>0:
                return VirtualMuscle(self.passive_length,self.active_length,other*self.radius,lambda d:other*self.passive_force(d),lambda d:other*self.active_force(d),self.angle_vector,self.step_skip,self.rest_length_function,self.forcing_function)
            else:
                raise NotImplementedError("Must be a positive integer")
        else:
            raise NotImplementedError("Must be a positive integer")

    @staticmethod
    def compute_length(control_points):
        current_control_points = np.array(control_points).T
        return _batch_norm(np.diff(current_control_points)).sum()
    
    def compute_radius(self,current_length):
        return np.sqrt(self.volume/(np.pi*current_length)) #constant density so volume must stay constant for mass conservation, compute radius based on volume change

    @staticmethod
    def compute_force_directions(control_points):
        start_muscle_direction = control_points[1]-control_points[0]
        end_muscle_direction = control_points[-2]-control_points[-1]
        return start_muscle_direction,end_muscle_direction
    
    def copy(self):
        return VirtualMuscle(self.passive_length,self.active_length,self.radius,self.passive_force,self.active_force,self.angle_vector,self.step_skip,self.rest_length_function,self.forcing_function)

    def update_callback(self,current_muscle_length,control_points):
        if self.current_step%self.step_skip==0 or self.current_step==1:
            self.callback_dict["position"].append(np.array(control_points).T)
            self.callback_dict["radius"].append(self.compute_radius(current_muscle_length)+np.zeros((len(control_points)-1,)))
        self.current_step +=1
    
    @staticmethod
    @njit(cache=True)
    def linear_interp(passive,active,activation_val):
        return passive*(1-activation_val)+active*activation_val

class RigidBodyRigidBodyVirtualMuscleConnection(FreeJoint):
    """
    This class creates a virtual muscle joint between two rigid bodies at a point offset from
    the center of mass of each of the rigid bodies. This joints constrains the relative movement between
    one point fixed with respect to each rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        virtual muscle class object
    vector_to_point_from_system_one_CoM : numpy array (3,)
        Vector to joint point with respect to the first rigid body's center of mass in body frame.
    vector_to_point_from_system_two_CoM : numpy array (3,)
        Vector to joint point with respect to the second rigid body's center of mass in body frame.
    activation_function: callable
        virtual muscle state as function of time (should be between 0 and 1)
    nu: float
        Damping coefficient of the joint.
    """

    def __init__(
        self,
        virtual_muscle,
        vector_to_point_from_system_one_CoM,
        vector_to_point_from_system_two_CoM,
        activation_function,
        nu,
    ):
        """

        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            virtual muscle class object
        vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to joint point with respect to the first rigid body's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to joint point with respect to the second rigid body's center of mass in body frame.
        activation_function: callable
            virtual muscle state as function of time (should be between 0 and 1)
        nu: float
            Damping coefficient of the joint.


        """
        self.nu = nu
        self.vector_to_point_from_system_one_CoM  = vector_to_point_from_system_one_CoM 
        self.vector_to_point_from_system_two_CoM  = vector_to_point_from_system_two_CoM 
        self.virtual_muscle =  virtual_muscle
        self.activation_function = activation_function

    def apply_forces(
        self, system_one, index_one, system_two, index_two, time
    ):
        """
        Apply joint force to the connected objects.

        Parameters
        ----------
        system_one : object
            Mesh rigid-body object
        system_two : object
            Mesh rigid-body object

        Returns
        -------

        """
        vector_to_point_system_one_world = system_one.director_collection[...,index_one].T@self.vector_to_point_from_system_one_CoM
        vector_to_point_system_two_world = system_two.director_collection[...,index_two].T@self.vector_to_point_from_system_two_CoM
        system_one_point_position_world = system_one.position_collection[...,index_one] + vector_to_point_system_one_world
        system_two_point_position_world = system_two.position_collection[...,index_two] + vector_to_point_system_two_world
        system_one_point_velocity_world = system_one.velocity_collection[...,index_one] +np.cross(system_one.director_collection[...,index_one].T@system_one.omega_collection[...,index_one],vector_to_point_system_one_world) #v_point = v_com + omega x r_point
        system_two_point_velocity_world = system_two.velocity_collection[...,index_two] +np.cross(system_two.director_collection[...,index_two].T@system_two.omega_collection[...,index_two],vector_to_point_system_two_world) #v_point = v_com + omega x r_point
        control_points = [system_one_point_position_world,system_two_point_position_world]
        current_muscle_length = self.virtual_muscle.compute_length(control_points)
        activation_value = self.activation_function(time)
        current_rest_length = self.virtual_muscle.rest_length_function(self.virtual_muscle.passive_length,self.virtual_muscle.active_length,activation_value)
        current_force_magnitude = self.virtual_muscle.forcing_function(
            self.virtual_muscle.passive_force(current_muscle_length-current_rest_length), #passive force
            self.virtual_muscle.active_force(current_muscle_length-current_rest_length), #active force
            activation_value,
        )
        start_direction,end_direction = self.virtual_muscle.compute_force_directions(control_points)
        system_one_force = current_force_magnitude*start_direction - self.nu*system_one_point_velocity_world
        system_two_force = current_force_magnitude*end_direction - self.nu*system_two_point_velocity_world
        system_one.external_forces[..., index_one] += system_one_force
        system_two.external_forces[..., index_two] += system_two_force
        system_one.external_torques[..., index_one] += system_one.director_collection[...,index_one]@np.cross(vector_to_point_system_one_world,system_one_force)  # rxF
        system_two.external_torques[..., index_two] += system_two.director_collection[...,index_two]@np.cross(vector_to_point_system_two_world,system_two_force)  # rxF
        
        self.virtual_muscle.update_callback(current_muscle_length,control_points)
        


class RigidBodyVirtualMuscleForcing(NoForces):
    """
    Parameters
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    vector_to_point_from_CoM : numpy array (3,)
        Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
    point_position : numpy array (3,)
        Position of the spring connection point with respect to the world frame.
    distance_function:
        distance between the two points as a function of time
    """
    def __init__(
        self,
        vector_to_point_from_CoM,
        point_position,
        virtual_muscle,
        nu,
        activation_function,
        point_velocity=np.zeros(3),
    ):
        """
        Parameters
        ----------
        vector_to_point_from_CoM : numpy array (3,)
            Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
        point_position : numpy array (3,)
            Position of the spring connection point with respect to the world frame.
        distance_function:
            distance between the two points as a function of time   
        point_velocity : numpy array (3,)
            velocity of the spring connection point with respect to the world frame.
        """
        self.vector_to_point_from_CoM = vector_to_point_from_CoM
        self.point_position = point_position
        self.point_velocity = point_velocity
        self.virtual_muscle =  virtual_muscle
        self.activation_function = activation_function
        self.nu = nu

    def apply_forces(self, system, time):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system : object
            rigid-body object
        Returns
        -------

        """
        vector_to_point_world = system.director_collection[...,0].T@self.vector_to_point_from_CoM
        connection_point_position_world = system.position_collection[...,0] + vector_to_point_world
        connection_point_velocity = system.velocity_collection[...,0] +np.cross(system.director_collection[...,0].T@system.omega_collection[...,0],vector_to_point_world) #v_point = v_com + omega x r_point
        control_points = [connection_point_position_world,self.point_position]
        current_muscle_length = self.virtual_muscle.compute_length(control_points)
        activation_value = self.activation_function(time)
        current_rest_length = self.virtual_muscle.rest_length_function(self.virtual_muscle.passive_length,self.virtual_muscle.active_length,activation_value)
        current_force_magnitude = self.virtual_muscle.forcing_function(
            self.virtual_muscle.passive_force(current_muscle_length-current_rest_length), #passive force
            self.virtual_muscle.active_force(current_muscle_length-current_rest_length), #active force
            activation_value,
        )
        start_direction,_ = self.virtual_muscle.compute_force_directions(control_points)

        total_force = current_force_magnitude*start_direction -self.nu*connection_point_velocity
        system.external_forces[..., 0] += total_force
        system.external_torques[..., 0] += system.director_collection[...,0]@np.cross(vector_to_point_world,total_force)  # rxF
        self.virtual_muscle.update_callback(current_muscle_length,control_points)

        

class RodVirtualMuscleParallelConnection(NoForces):
    """
    Parameters
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    vector_to_point_from_CoM : numpy array (3,)
        Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
    point_position : numpy array (3,)
        Position of the spring connection point with respect to the world frame.
    distance_function:
        distance between the two points as a function of time
    """
    def __init__(
        self,
        vectors_to_control_points_from_rod_elements,
        start_element_connection_idx,
        end_element_connection_idx,
        virtual_muscle,
        activation_function,
    ):
        """
        Parameters
        ----------
        vectors_to_control_points_from_rod_elements : list of n_elem lists containing the vector to control points from rod elements
            Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
        """
        self.vectors_to_control_points_from_rod_elements = vectors_to_control_points_from_rod_elements
        self.start_element_connection_idx = start_element_connection_idx
        self.end_element_connection_idx = end_element_connection_idx       
        self.virtual_muscle =  virtual_muscle
        self.activation_function = activation_function

    def apply_forces(self, system, time):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system : object
            rigid-body object
        Returns
        -------

        """
        control_points = []
        element_positions = _node_to_element_position(system.position_collection)
        for element_idx,element_control_point_vectors in enumerate(self.vectors_to_control_points_from_rod_elements):
            for control_point_vector in element_control_point_vectors:
                control_points.append(element_positions[...,element_idx] + system.director_collection[...,element_idx].T@control_point_vector)
        current_muscle_length = self.virtual_muscle.compute_length(control_points)
        activation_value = self.activation_function(time)
        current_rest_length = self.virtual_muscle.rest_length_function(self.virtual_muscle.passive_length,self.virtual_muscle.active_length,activation_value)
        current_force_magnitude = self.virtual_muscle.forcing_function(
            self.virtual_muscle.passive_force(current_muscle_length-current_rest_length), #passive force
            self.virtual_muscle.active_force(current_muscle_length-current_rest_length), #active force
            activation_value,
        )
        start_direction,end_direction = self.virtual_muscle.compute_force_directions(control_points)
        element_forces = np.zeros_like(element_positions)
        start_force = current_force_magnitude*start_direction
        end_force = current_force_magnitude*end_direction
        element_forces[...,self.start_element_connection_idx] = start_force
        element_forces[...,self.end_element_connection_idx] = end_force

        _elements_to_nodes_inplace(element_forces,system.external_forces)
        start_torque_arm = system.director_collection[...,self.start_element_connection_idx].T@self.vectors_to_control_points_from_rod_elements[self.start_element_connection_idx][0]
        system.external_torques[..., self.start_element_connection_idx] += system.director_collection[...,self.start_element_connection_idx]@np.cross(start_torque_arm,start_force)  # rxF
        end_torque_arm = system.director_collection[...,self.end_element_connection_idx].T@self.vectors_to_control_points_from_rod_elements[self.end_element_connection_idx][-1]
        system.external_torques[..., self.end_element_connection_idx] += system.director_collection[...,self.end_element_connection_idx]@np.cross(end_torque_arm,end_force)  # rxF
        
        self.virtual_muscle.update_callback(current_muscle_length,control_points)
