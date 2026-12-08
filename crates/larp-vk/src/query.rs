//! Query pools: timestamps, occlusion and pipeline statistics.
//!
//! The D3D12 host makes `ID3D12QueryHeap`s for the title's queries and for
//! its own frame timing. Vulkan has `VkQueryPool` with the same kinds:
//! `TIMESTAMP` for the clock, `OCCLUSION` for visibility, and
//! `PIPELINE_STATISTICS` for the counters.

use ash::vk;

use crate::commands::CommandList;
use crate::device::Device;
use crate::Result;

/// A query pool.
pub struct QueryPool {
    device: Device,
    pool: vk::QueryPool,
    kind: vk::QueryType,
    count: u32,
}

impl QueryPool {
    /// Makes a pool of `count` queries of `kind`.
    pub fn new(device: &Device, kind: vk::QueryType, count: u32) -> Result<Self> {
        Self::with_statistics(device, kind, count, vk::QueryPipelineStatisticFlags::empty())
    }

    /// Makes a pool, with the pipeline statistics to count.
    pub fn with_statistics(
        device: &Device,
        kind: vk::QueryType,
        count: u32,
        statistics: vk::QueryPipelineStatisticFlags,
    ) -> Result<Self> {
        anyhow::ensure!(count > 0, "an empty query pool");
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(kind)
            .query_count(count)
            .pipeline_statistics(statistics);
        // SAFETY: the device is alive.
        let pool = unsafe { device.raw().create_query_pool(&info, None) }
            .map_err(|error| anyhow::anyhow!("creating a query pool: {error}"))?;
        Ok(Self {
            device: device.clone(),
            pool,
            kind,
            count,
        })
    }

    pub fn handle(&self) -> vk::QueryPool {
        self.pool
    }

    pub fn kind(&self) -> vk::QueryType {
        self.kind
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// Resets `count` queries starting at `first`, from the host.
    pub fn reset(&self, first: u32, count: u32) -> Result<()> {
        self.check_range(first, count)?;
        // SAFETY: the pool is alive and the caller guarantees the queries
        // are not in flight.
        unsafe {
            self.device
                .raw()
                .reset_query_pool(self.pool, first, count)
        };
        Ok(())
    }

    /// Reads `count` 64-bit results.
    pub fn results(&self, first: u32, count: u32, flags: vk::QueryResultFlags, out: &mut [u64]) -> Result<()> {
        self.check_range(first, count)?;
        anyhow::ensure!(out.len() >= count as usize, "result buffer too small");
        // SAFETY: the pool is alive and the caller guarantees the queries
        // have completed (a wait with the NOT_READY flag otherwise).
        unsafe {
            self.device
                .raw()
                .get_query_pool_results::<u64>(self.pool, first, &mut out[..count as usize], flags)
        }
        .map_err(|error| anyhow::anyhow!("reading query results: {error:?}"))
    }

    /// Reads `count` 32-bit results.
    pub fn results_u32(&self, first: u32, count: u32, flags: vk::QueryResultFlags, out: &mut [u32]) -> Result<()> {
        self.check_range(first, count)?;
        anyhow::ensure!(out.len() >= count as usize, "result buffer too small");
        // SAFETY: as above.
        unsafe {
            self.device
                .raw()
                .get_query_pool_results::<u32>(self.pool, first, &mut out[..count as usize], flags)
        }
        .map_err(|error| anyhow::anyhow!("reading query results: {error:?}"))
    }

    fn check_range(&self, first: u32, count: u32) -> Result<()> {
        anyhow::ensure!(
            first.saturating_add(count) <= self.count,
            "queries {first}..{} past the pool's {}",
            first + count,
            self.count
        );
        Ok(())
    }
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive; the caller only drops the pool
        // after its queries completed.
        unsafe { self.device.raw().destroy_query_pool(self.pool, None) };
    }
}

impl std::fmt::Debug for QueryPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryPool")
            .field("kind", &self.kind)
            .field("count", &self.count)
            .finish()
    }
}

/// Frame timing over a pair of timestamp queries.
///
/// [`begin`](Self::begin) and [`end`](Self::end) bracket a frame's commands,
/// and [`frame_nanos`](Self::frame_nanos) turns the two GPU timestamps into
/// nanoseconds once the submission that wrote them has completed. The
/// D3D12 host uses it for the overlay's frame time and for the profiler.
pub struct FrameStats {
    pool: QueryPool,
}

impl FrameStats {
    /// Two timestamp queries on `device`.
    pub fn new(device: &Device) -> Result<Self> {
        anyhow::ensure!(
            device.graphics_queue().timestamp_valid_bits() > 0,
            "the graphics queue cannot write timestamps"
        );
        Ok(Self {
            pool: QueryPool::new(device, vk::QueryType::TIMESTAMP, 2)?,
        })
    }

    /// The raw pool, for command lists that reset it on the GPU timeline.
    pub fn handle(&self) -> vk::QueryPool {
        self.pool.handle()
    }

    /// Resets both queries from the host: call with nothing in flight.
    pub fn reset(&self) -> Result<()> {
        self.pool.reset(0, 2)
    }

    /// Writes the frame's start timestamp (query 0).
    pub fn begin(&self, list: &mut CommandList) {
        list.write_timestamp(vk::PipelineStageFlags2::TOP_OF_PIPE, self.pool.handle(), 0);
    }

    /// Writes the frame's end timestamp (query 1).
    pub fn end(&self, list: &mut CommandList) {
        list.write_timestamp(vk::PipelineStageFlags2::BOTTOM_OF_PIPE, self.pool.handle(), 1);
    }

    /// The nanoseconds between the two timestamps.
    ///
    /// The queries are read without waiting: call it after the submission
    /// that wrote them completed (a fence wait or queue idle).
    pub fn frame_nanos(&self) -> Result<u64> {
        let mut ticks = [0u64; 2];
        self.pool
            .results(0, 2, vk::QueryResultFlags::TYPE_64, &mut ticks)?;
        let period = self.pool.device.adapter().timestamp_period as f64;
        let ticks = ticks[1].saturating_sub(ticks[0]);
        Ok((ticks as f64 * period).round() as u64)
    }
}
