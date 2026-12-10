// SPDX-License-Identifier: Apache-2.0

mod core;
mod options;
mod state;

use std::collections::VecDeque;

use indexmap::IndexMap;
pub use options::TaskAssignerOptions;

use crate::driver::task_assigner::state::{DriverResource, WorkerResource};
use crate::id::{TaskKey, WorkerId};
use crate::task::scheduling::{TaskAssignment, TaskRegion};

/// Manages task queuing and assignment across the driver and worker slots.
pub struct TaskAssigner {
    options: TaskAssignerOptions,
    driver: DriverResource,
    workers: IndexMap<WorkerId, WorkerResource>,
    /// A lookup table from task attempts to the place they are assigned to.
    /// This is more convenient than finding the task attempt in the task slots.
    ///
    /// Each task attempt can only be assigned once throughout its lifetime.
    ///
    /// This lookup table is updated when the task attempt is assigned,
    /// but there is no need to remove the task attempt when it is completed, as
    /// the mapping is still valid for historical purposes.
    task_assignments: IndexMap<TaskKey, TaskAssignment>,
    /// Pending task regions waiting to be assigned to available driver or worker slots.
    task_queue: VecDeque<TaskRegion>,
    /// Whether task regions that need worker task slots wait in the queue.
    /// The driver holds placement once, while the initial workers register,
    /// so that the first task region is spread across them instead of landing
    /// on the first worker that registers.
    hold_worker_placement: bool,
}

impl TaskAssigner {
    pub fn new(options: TaskAssignerOptions) -> Self {
        Self {
            options,
            driver: DriverResource::default(),
            workers: IndexMap::new(),
            task_assignments: IndexMap::new(),
            task_queue: VecDeque::new(),
            hold_worker_placement: false,
        }
    }
}
