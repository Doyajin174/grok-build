//! ACP connection to the housing TypeScript backend over persistent stdio.
//!
//! `HOUSING_ACP_AGENT_CMD` is intentionally an environment-selected local
//! integration seam. The pager remains an ACP client; it does not own housing
//! sessions, provider state, or tool state.

use std::{
    sync::{Arc, Mutex},
    thread,
};

use anyhow::{Context as _, Result};
use tokio::sync::oneshot;
use tokio_util::{
    compat::{TokioAsyncReadCompatExt as _, TokioAsyncWriteCompatExt as _},
    sync::CancellationToken,
};

use agent_client_protocol as acp;
use xai_acp_lib::{
    AcpClientChannel, AcpGatewayReceiver, AcpGatewaySender, LineBufferedRead, acp_channels,
};
use xai_grok_shell::{
    agent::config::Config as AgentConfig, auth::AuthManager, util::grok_home::grok_home,
};
use xai_grok_telemetry::{
    process_info::{Entrypoint, Interactivity, LeaderMode, ProcessIdentity, set_identity},
    startup::{self, StartupPhase},
};

use super::{AcpConnection, ConnectFlags};

const HOUSING_ACP_AGENT_CMD: &str = "HOUSING_ACP_AGENT_CMD";

/// A parsed command deliberately avoids invoking a shell. The supplied
/// environment value supports ordinary POSIX quoting via `shlex`.
#[derive(Debug, PartialEq, Eq)]
struct AgentCommand {
    program: String,
    args: Vec<String>,
}

fn parse_agent_command(raw: &str) -> Result<AgentCommand> {
    let parts = shlex::split(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "{HOUSING_ACP_AGENT_CMD} contains unmatched shell-style quotes; expected a command and arguments"
        )
    })?;
    let (program, args) = parts
        .split_first()
        .ok_or_else(|| anyhow::anyhow!("{HOUSING_ACP_AGENT_CMD} must name an ACP agent command"))?;
    if program.trim().is_empty() {
        anyhow::bail!("{HOUSING_ACP_AGENT_CMD} must name an ACP agent command");
    }
    Ok(AgentCommand {
        program: program.clone(),
        args: args.to_vec(),
    })
}

/// Child-process bridge whose typed channel matches the existing pager ACP
/// connection shape.
struct HousingStdioBridge {
    channel: AcpClientChannel,
    cancel: CancellationToken,
    thread_handle: thread::JoinHandle<Result<()>>,
}

impl HousingStdioBridge {
    async fn spawn(parent_cancel: &CancellationToken, command: AgentCommand) -> Result<Self> {
        let (client_channel, agent_channel) = acp_channels();
        let (ready_tx, ready_rx) = oneshot::channel::<Result<()>>();
        let ready_tx = Arc::new(Mutex::new(Some(ready_tx)));
        let cancel = parent_cancel.child_token();
        let worker_cancel = cancel.clone();
        let worker_ready_tx = ready_tx.clone();

        let thread_handle = thread::Builder::new()
            .name("pager-housing-acp-stdio".into())
            .spawn(move || -> Result<()> {
                let result = (|| -> Result<()> {
                    let mut builder = tokio::runtime::Builder::new_current_thread();
                    let runtime = xai_tty_utils::runtime::apply_blocking_pool(builder.enable_all())
                        .build()
                        .context("failed to start housing ACP runtime")?;
                    let local = tokio::task::LocalSet::new();
                    let ready_for_runtime = worker_ready_tx.clone();
                    local.block_on(&runtime, async move {
                        let mut child = tokio::process::Command::new(&command.program)
                            .args(&command.args)
                            .stdin(std::process::Stdio::piped())
                            .stdout(std::process::Stdio::piped())
                            .stderr(std::process::Stdio::inherit())
                            .kill_on_drop(true)
                            .spawn()
                            .with_context(|| {
                                format!(
                                    "failed to start housing ACP agent from {HOUSING_ACP_AGENT_CMD}: {}",
                                    command.program
                                )
                            })?;
                        let stdin = child.stdin.take().context("housing ACP agent stdin is unavailable")?;
                        let stdout = child.stdout.take().context("housing ACP agent stdout is unavailable")?;

                        let gateway_tx = AcpGatewaySender::new(agent_channel.tx).with_tracing(true);
                        let incoming = LineBufferedRead::spawn_local(stdout.compat());
                        let (connection, handle_io) = acp::ClientSideConnection::new(
                            gateway_tx,
                            stdin.compat_write(),
                            incoming,
                            |future| {
                                tokio::task::spawn_local(future);
                            },
                        );
                        let gateway_rx =
                            AcpGatewayReceiver::new(agent_channel.rx, connection).with_tracing(true);

                        let io_cancel = worker_cancel.clone();
                        tokio::task::spawn_local(async move {
                            if let Err(error) = handle_io.await {
                                tracing::warn!(%error, "housing ACP stdio transport stopped");
                            }
                            io_cancel.cancel();
                        });
                        let gateway_cancel = worker_cancel.clone();
                        tokio::task::spawn_local(async move {
                            gateway_rx.run().await;
                            gateway_cancel.cancel();
                        });

                        if let Some(tx) = ready_for_runtime.lock().expect("ready mutex poisoned").take() {
                            let _ = tx.send(Ok(()));
                        }

                        tokio::select! {
                            _ = worker_cancel.cancelled() => {
                                if child.try_wait()?.is_none() {
                                    child.kill().await.context("failed to stop housing ACP agent")?;
                                }
                                Ok(())
                            }
                            status = child.wait() => {
                                let status = status.context("failed while waiting for housing ACP agent")?;
                                worker_cancel.cancel();
                                anyhow::bail!("housing ACP agent exited unexpectedly with {status}")
                            }
                        }
                    })
                })();

                if let Err(error) = &result
                    && let Some(tx) = worker_ready_tx.lock().expect("ready mutex poisoned").take()
                {
                    let _ = tx.send(Err(anyhow::anyhow!("{error:#}")));
                }
                result
            })
            .context("failed to spawn housing ACP transport thread")?;

        match ready_rx.await {
            Ok(Ok(())) => Ok(Self {
                channel: client_channel,
                cancel,
                thread_handle,
            }),
            Ok(Err(error)) => {
                let _ = tokio::task::spawn_blocking(move || thread_handle.join()).await;
                Err(error)
            }
            Err(_) => {
                let joined = tokio::task::spawn_blocking(move || thread_handle.join()).await;
                match joined {
                    Ok(Ok(Err(error))) => Err(error),
                    Ok(Ok(Ok(()))) => {
                        anyhow::bail!("housing ACP transport stopped before it became ready")
                    }
                    Ok(Err(_)) | Err(_) => anyhow::bail!(
                        "housing ACP transport thread panicked before it became ready"
                    ),
                }
            }
        }
    }
}

pub(super) async fn connect(
    cancel: &CancellationToken,
    flags: ConnectFlags,
    raw_config: &toml::Value,
) -> Result<AcpConnection> {
    let raw_command = std::env::var(HOUSING_ACP_AGENT_CMD).with_context(|| {
        format!("{HOUSING_ACP_AGENT_CMD} must be set to start the housing ACP agent")
    })?;
    let command = parse_agent_command(&raw_command)?;

    // The pager still constructs this required field for voice consumers, but
    // does not configure a refresher or invoke any Grok agent lifecycle.
    let agent_config = AgentConfig::new_from_toml_cfg(raw_config)
        .map_err(|error| anyhow::anyhow!("Failed to create pager config: {error}"))?;
    let auth_manager = std::sync::Arc::new(AuthManager::new(
        &grok_home(),
        agent_config.grok_com_config.clone(),
    ));

    startup::enter(StartupPhase::SpawnWorker);
    let bridge = HousingStdioBridge::spawn(cancel, command).await?;
    let tx = bridge.channel.tx.clone();

    startup::enter(StartupPhase::AcpInitialize);
    let initialized = super::initialize(&tx, &flags).await;
    let (
        models,
        is_grok_shell,
        auth_methods,
        default_auth_method_id,
        available_commands,
        cancel_rewind_enabled,
        session_recap_available,
        feedback_trace_offer,
    ) = match initialized {
        Ok(value) => value,
        Err(error) => {
            bridge.cancel.cancel();
            let _ = tokio::task::spawn_blocking(move || bridge.thread_handle.join()).await;
            return Err(error);
        }
    };

    let (needs_login, login_label, login_method_id, auth_start_mode) =
        super::startup_auth_metadata(&auth_methods);
    startup::enter(StartupPhase::EagerAuth);
    let (needs_login, login_label, login_method_id, auth_start_mode, auth_meta) =
        super::bounded_eager_auth(
            &tx,
            &auth_methods,
            default_auth_method_id.as_ref(),
            needs_login,
            login_label,
            login_method_id,
            auth_start_mode,
        )
        .await;

    set_identity(ProcessIdentity {
        entrypoint: Entrypoint::Pager,
        leader: LeaderMode::Standalone,
        interactivity: Interactivity::Interactive,
    });

    let HousingStdioBridge {
        channel,
        cancel,
        thread_handle,
    } = bridge;

    Ok(AcpConnection {
        tx,
        rx: channel.rx,
        models,
        is_grok_shell,
        auth_methods,
        cancel,
        agent_thread: Some(thread_handle),
        available_commands,
        needs_login,
        login_label,
        login_method_id,
        auth_start_mode,
        auth_meta,
        leader_status_rx: None,
        cancel_rewind_enabled,
        session_recap_available,
        feedback_trace_offer,
        auth_manager,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quoted_agent_arguments() {
        assert_eq!(
            parse_agent_command("node ./scripts/acp agent.mjs --name 'housing agent'").unwrap(),
            AgentCommand {
                program: "node".into(),
                args: vec![
                    "./scripts/acp".into(),
                    "agent.mjs".into(),
                    "--name".into(),
                    "housing agent".into(),
                ],
            }
        );
    }

    #[test]
    fn rejects_empty_agent_command() {
        assert!(parse_agent_command("  ").is_err());
    }

    #[test]
    fn rejects_unmatched_agent_command_quote() {
        assert!(parse_agent_command("node 'unterminated").is_err());
    }
}
