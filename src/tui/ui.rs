//! `view`: pure rendering of the state. It reads `App` and never computes statistics.

use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Tabs, Wrap};
use ratatui::Frame;

use super::app::{App, Computation, Tab, MIN_HEIGHT, MIN_WIDTH};
use super::tabs::preview;
use super::widgets::{matrix_panel, steering_panel};

pub fn view(frame: &mut Frame, app: &App) {
    let area = frame.area();
    let theme = &app.theme;
    if area.width < MIN_WIDTH || area.height < MIN_HEIGHT {
        let message = Paragraph::new(Line::styled(
            tr!(
                "Terminal too small ({MIN_WIDTH}×{MIN_HEIGHT} minimum)",
                "Terminal trop petit ({MIN_WIDTH}×{MIN_HEIGHT} minimum)"
            ),
            theme.strong(),
        ))
        .alignment(Alignment::Center)
        .wrap(Wrap { trim: true });
        frame.render_widget(message, area);
        return;
    }
    let [tabs_area, body, status] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Min(0),
        Constraint::Length(1),
    ])
    .areas(area);

    let selected = match app.tab {
        Tab::Inspector => 0,
        Tab::Steering => 1,
        Tab::Preview => 2,
    };
    let mut titles = vec![
        crate::i18n::pick("1 Weight inspector", "1 Inspecteur de poids"),
        "2 Steering vector",
    ];
    if app.preview.is_some() {
        titles.push("3 Preview live");
    }
    let tabs = Tabs::new(titles)
        .select(selected)
        .style(theme.dim())
        .highlight_style(theme.selected())
        .block(
            Block::bordered()
                .border_style(theme.accent())
                .title(Span::styled(" surgeon tui ", theme.strong())),
        );
    frame.render_widget(tabs, tabs_area);

    match (app.model.is_none() && app.vector.is_none(), app.tab) {
        (true, _) => welcome(frame, body, app),
        (false, Tab::Inspector) => matrix_panel::render_inspector(frame, body, app),
        (false, Tab::Steering) => steering_panel::render_steering(frame, body, app),
        (false, Tab::Preview) => {
            if let Some(state) = &app.preview {
                preview::view(frame, body, state, theme);
            }
        }
    }
    status_bar(frame, status, app);
    if app.help {
        help_overlay(frame, area, app);
    }
}

fn welcome(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let lines = vec![
        Line::styled(
            crate::i18n::pick(
                "No model or vector loaded.",
                "Aucun modèle ni vecteur chargé.",
            ),
            theme.strong(),
        ),
        Line::raw(""),
        Line::styled(
            crate::i18n::pick(
                "Inspect the MLP weights of a SafeTensors model:",
                "Inspecter les poids MLP d'un modèle SafeTensors :",
            ),
            theme.dim(),
        ),
        Line::styled(
            crate::i18n::pick(
                "  surgeon tui --model <MODELS_DIR>/my-model",
                "  surgeon tui --model <MODELS_DIR>/mon-modele",
            ),
            theme.strong(),
        ),
        Line::raw(""),
        Line::styled(
            crate::i18n::pick(
                "View a vector made by surgeon extract:",
                "Visualiser un vecteur produit par surgeon extract :",
            ),
            theme.dim(),
        ),
        Line::styled(
            "  surgeon tui --vector direction.safetensors",
            theme.strong(),
        ),
        Line::raw(""),
        Line::styled(
            crate::i18n::pick(
                "Both together check that the sizes match.",
                "Les deux ensemble vérifient la compatibilité des tailles.",
            ),
            theme.dim(),
        ),
        Line::styled(
            crate::i18n::pick("? help · q quit", "? aide · q quitter"),
            theme.dim(),
        ),
    ];
    let block = Block::bordered()
        .border_style(theme.accent())
        .title(Span::styled(
            crate::i18n::pick(" Welcome ", " Bienvenue "),
            theme.strong(),
        ));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn status_bar(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let keys = match app.tab {
        Tab::Inspector => crate::i18n::pick(
            "Tab tab · ↑↓ layer · ←→ projection · l log · ? help · q quit",
            "Tab onglet · ↑↓ couche · ←→ projection · l log · ? aide · q quitter",
        ),
        Tab::Steering => crate::i18n::pick(
            "Tab tab · ←→ scroll · +/- zoom · ↑↓ top-10 · ? help · q quit",
            "Tab onglet · ←→ défiler · +/- zoom · ↑↓ top-10 · ? aide · q quitter",
        ),
        Tab::Preview => app.preview.as_ref().map_or("", |p| p.keys_hint()),
    };
    let state = match &app.computation {
        Computation::Running { .. } => tr!("{} computing…", "{} calcul…", app.spinner()),
        Computation::Done(Err(_)) => crate::i18n::pick("error", "erreur").to_owned(),
        Computation::Done(Ok(_)) => crate::i18n::pick("ready", "prêt").to_owned(),
        Computation::Idle => String::new(),
    };
    let path = app
        .model
        .as_ref()
        .map(|m| m.path.display().to_string())
        .or_else(|| app.vector.as_ref().map(|v| v.path.display().to_string()))
        .unwrap_or_default();
    let room =
        (area.width as usize).saturating_sub(keys.chars().count() + state.chars().count() + 6);
    let line = Line::from(vec![
        Span::styled(keys, theme.dim()),
        Span::raw("  "),
        Span::styled(crate::ui::truncate_middle(&path, room), theme.dim()),
        Span::raw("  "),
        Span::styled(state, theme.strong()),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

fn help_overlay(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let rows = [
        (
            "Tab / Shift+Tab",
            crate::i18n::pick("switch tab", "changer d'onglet"),
        ),
        (
            "↑ / ↓",
            crate::i18n::pick(
                "layer (tab 1) · top-10 (tab 2)",
                "couche (onglet 1) · top-10 (onglet 2)",
            ),
        ),
        (
            "← / →",
            crate::i18n::pick(
                "projection (tab 1) · scroll the components (tab 2)",
                "projection (onglet 1) · défiler les composantes (onglet 2)",
            ),
        ),
        (
            "PgUp / PgDn",
            crate::i18n::pick("±10 layers", "±10 couches"),
        ),
        (
            "Home / End",
            crate::i18n::pick("first / last layer", "première / dernière couche"),
        ),
        (
            "l",
            crate::i18n::pick(
                "linear / logarithmic scale",
                "échelle linéaire / logarithmique",
            ),
        ),
        (
            "+ / -",
            crate::i18n::pick("zoom of the components", "zoom des composantes"),
        ),
        (
            "?",
            crate::i18n::pick("show / hide this help", "afficher / masquer cette aide"),
        ),
        (
            "q · Esc · Ctrl-C",
            crate::i18n::pick(
                "quit (Esc closes the help first)",
                "quitter (Esc ferme d'abord l'aide)",
            ),
        ),
    ];
    let lines: Vec<Line> = rows
        .iter()
        .map(|(k, v)| {
            Line::from(vec![
                Span::styled(format!("{k:<18}"), theme.strong()),
                Span::styled(*v, theme.dim()),
            ])
        })
        .collect();
    let width = 72.min(area.width);
    let height = (rows.len() as u16 + 2).min(area.height);
    let popup = Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    );
    frame.render_widget(Clear, popup);
    let block = Block::bordered()
        .border_style(theme.accent())
        .title(Span::styled(
            crate::i18n::pick(" Help ", " Aide "),
            theme.strong(),
        ));
    frame.render_widget(Paragraph::new(lines).block(block), popup);
}
