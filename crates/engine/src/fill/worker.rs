//! The Sneaky Erase worker thread: it owns the loaded model and makes the fills the session queued,
//! one at a time, so the UI thread never runs the model. The session sends [`Job`]s and applies
//! [`Outcome`]s in [`crate::Session::fill_poll`].
//!
//! Every job runs under `catch_unwind`: a panic inside candle becomes an error outcome, drops the
//! (possibly inconsistent) model and leaves the worker ready for the next job. The pending count
//! drops only after a job's reply is sent, so a caller that sees no pending jobs has seen every
//! reply. The model is unloaded after [`IDLE_UNLOAD`] without jobs.
//!
//! A job for a spot supersedes the ones queued before it for the same spot (a drag queues one per
//! frame): those are skipped, and one that was already running when it came is not applied.

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use lightcraft_develop::{DevelopSettings, Spot, StoredFill};
use lightcraft_fill::Inpaint;
use lightcraft_pipeline::SourceInfo;

use crate::PhotoId;
use crate::media::SourceRef;

/// Unload the model after this long without a job.
pub const IDLE_UNLOAD: Duration = Duration::from_secs(10 * 60);

/// One fill to make.
pub struct Job {
    pub photo: PhotoId,
    pub index: usize,
    /// The spot as it was when queued: the outcome applies only to a spot that still matches.
    pub spot: Spot,
    /// Where the photo's full-size source comes from: the worker decodes it (never the session's
    /// thread) and drops it when the job ends.
    pub source: SourceRef,
    /// The photo's facts when queued (the decoder's own, when it has them, win).
    pub info: SourceInfo,
    /// The settings (with the spot) at the time: what the stage the model sees is rendered from.
    pub settings: DevelopSettings,
    /// The model to use instead of loading one from `dir` (tests).
    pub model: Option<Arc<dyn Inpaint>>,
    /// Where the model's weights are.
    pub dir: Option<PathBuf>,
    /// The most bytes the fill may take (what is left of the photo's budget).
    pub budget: usize,
    /// Set by [`Worker::submit`] (a job from before a cancel is skipped): leave it 0.
    pub epoch: u64,
    /// Set by [`Worker::submit`] (a newer job for the same spot supersedes this one): leave it 0.
    pub generation: u64,
    pub reply: mpsc::Sender<Outcome>,
}

/// A finished job: the fill, or why there is none.
pub struct Outcome {
    pub photo: PhotoId,
    /// The spot the fill is for (found by its stroke, wherever it is now).
    pub spot: Spot,
    pub result: Result<Option<StoredFill>, String>,
}

/// Counters the session reads without locking.
#[derive(Default)]
struct Shared {
    /// Jobs queued or running.
    pending: AtomicUsize,
    /// Bumped by [`Worker::clear`].
    epoch: AtomicU64,
    loaded: AtomicBool,
    /// The last generation handed out.
    generation: AtomicU64,
    /// The newest job's generation for each (photo, spot index) with a job queued or running.
    newest: Mutex<HashMap<(PhotoId, usize), u64>>,
}

impl Shared {
    fn newest(&self) -> std::sync::MutexGuard<'_, HashMap<(PhotoId, usize), u64>> {
        self.newest.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// No newer job for `job`'s spot has been queued.
    fn is_newest(&self, job: &Job) -> bool {
        self.newest().get(&(job.photo, job.index)).is_none_or(|g| *g == job.generation)
    }

    /// `job` is done: its spot has no job left unless a newer one was queued.
    fn forget(&self, job: &Job) {
        let mut newest = self.newest();
        if newest.get(&(job.photo, job.index)) == Some(&job.generation) {
            newest.remove(&(job.photo, job.index));
        }
    }
}

/// Decrements the pending count when dropped (also when unwinding).
struct Done<'a>(&'a AtomicUsize);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        let _ = self.0.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| Some(n.saturating_sub(1)));
    }
}

/// The session's handle on the worker thread (started on the first job, restarted if it ever
/// ends), and the channel its outcomes come back on.
pub struct Worker {
    tx: Option<mpsc::Sender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    shared: Arc<Shared>,
    results: (mpsc::Sender<Outcome>, mpsc::Receiver<Outcome>),
}

impl Default for Worker {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self { tx: None, thread: None, shared: Arc::default(), results: (tx, rx) }
    }
}

impl Worker {
    fn dead(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| t.is_finished())
    }

    /// Jobs queued or running.
    pub fn pending(&self) -> usize {
        if self.dead() { 0 } else { self.shared.pending.load(Ordering::SeqCst) }
    }

    /// The model is in memory.
    pub fn loaded(&self) -> bool {
        !self.dead() && self.shared.loaded.load(Ordering::SeqCst)
    }

    /// Where jobs' outcomes go.
    pub fn reply(&self) -> mpsc::Sender<Outcome> {
        self.results.0.clone()
    }

    /// The outcomes that have arrived.
    pub fn take_results(&self) -> Vec<Outcome> {
        self.results.1.try_iter().collect()
    }

    /// Drop the queued jobs (the one running finishes, and its outcome is dropped too).
    pub fn clear(&self) {
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Queue `job`; returns at once.
    pub fn submit(&mut self, mut job: Job) -> Result<(), String> {
        if self.dead() {
            // a thread that ended took its counters' meaning with it
            self.tx = None;
            self.thread = None;
            self.shared = Arc::default();
        }
        job.epoch = self.shared.epoch.load(Ordering::SeqCst);
        job.generation = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.shared.newest().insert((job.photo, job.index), job.generation);
        self.shared.pending.fetch_add(1, Ordering::SeqCst);
        let job = match &self.tx {
            Some(tx) => match tx.send(job) {
                Ok(()) => return Ok(()),
                Err(mpsc::SendError(job)) => job,
            },
            None => job,
        };
        // (re)start the thread
        let (tx, rx) = mpsc::channel();
        let shared = self.shared.clone();
        match std::thread::Builder::new().name("sneaky-erase".into()).spawn(move || run(&rx, &shared, IDLE_UNLOAD)) {
            Ok(t) => {
                self.thread = Some(t);
                self.tx = Some(tx.clone());
                tx.send(job).map_err(|_| "the Sneaky Erase worker stopped".to_string())
            }
            Err(e) => {
                let _ = self.shared.pending.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| Some(n.saturating_sub(1)));
                Err(format!("could not start the Sneaky Erase worker: {e}"))
            }
        }
    }
}

/// The model the worker holds, and the folder it came from.
type Loaded = Option<(PathBuf, Arc<dyn Inpaint>)>;

fn run(rx: &mpsc::Receiver<Job>, shared: &Shared, idle: Duration) {
    let mut loaded: Loaded = None;
    loop {
        let job = match rx.recv_timeout(idle) {
            Ok(j) => j,
            Err(RecvTimeoutError::Timeout) => {
                if loaded.take().is_some() {
                    shared.loaded.store(false, Ordering::SeqCst);
                    log::info!("the Sneaky Erase model was unloaded after {} minutes without use", idle.as_secs() / 60);
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let done = Done(&shared.pending);
        // (skipped when cancelled or superseded while queued; not applied when that happened while it ran)
        let live = |job: &Job| job.epoch == shared.epoch.load(Ordering::SeqCst) && shared.is_newest(job);
        if live(&job) {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| run_job(&mut loaded, &job))).unwrap_or_else(|_| {
                loaded = None;
                Err("the Sneaky Erase model stopped unexpectedly".to_string())
            });
            shared.loaded.store(loaded.is_some() || job.model.is_some(), Ordering::SeqCst);
            if live(&job) {
                let _ = job.reply.send(Outcome { photo: job.photo, spot: job.spot.clone(), result: result.map(Some) });
            }
        }
        shared.forget(&job);
        drop(done);
    }
}

fn run_job(loaded: &mut Loaded, job: &Job) -> Result<StoredFill, String> {
    let model: Arc<dyn Inpaint> = match (&job.model, &job.dir) {
        (Some(m), _) => m.clone(),
        (None, Some(dir)) => match loaded {
            Some((d, m)) if d == dir => m.clone(),
            _ => {
                let m = super::load_model(dir)?;
                *loaded = Some((dir.clone(), m.clone()));
                m
            }
        },
        (None, None) => return Err("no folder is set for the Sneaky Erase model".into()),
    };
    let decoded = job.source.load_source()?;
    let info = decoded.info_or(job.info.clone());
    super::fill_from(&*model, &decoded.image, &info, &job.settings, job.index, job.budget)
}
