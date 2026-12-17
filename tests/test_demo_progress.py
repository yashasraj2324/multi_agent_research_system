from demo.progress import DONE, FAILED, WAITING, WORKING, RunTracker


def ev(agent, stage, message="", level="info"):
    return {"agent": agent, "stage": stage, "message": message, "level": level}


# The same order the orchestrator emits for a standard (non-deep) run.
RUN = [
    ev("Memory", "init", "session_id=abc"),
    ev("Planner", "start", "Decomposing query"),
    ev("Planner", "done", "Plan ready: 3 subtasks"),
    ev("Search", "spawn", "[st1] market"),
    ev("Search", "spawn", "[st2] players"),
    ev("Search", "spawn", "[st3] limits"),
    ev("Search", "start", "[st1] market"),
    ev("Search", "start", "[st2] players"),
    ev("Search", "start", "[st3] limits"),
    ev("Search", "done", "[st2] 4 findings"),
    ev("Search", "error", "[st3] failed: timeout", "error"),
    ev("Search", "done", "[st1] 5 findings"),
    ev("Summarizer", "start", "Merging"),
    ev("Summarizer", "done", "Synthesis brief ready"),
    ev("Outliner", "start", "Generating outline"),
    ev("Outliner", "done", "Outline ready: 4 sections."),
    ev("SectionWriter", "start", "Spawning 4 writers in parallel…"),
    ev("SectionWriter", "done", "Finished section 2/4: Players"),
    ev("SectionWriter", "done", "Finished section 1/4: Basics"),
    ev("SectionWriter", "done", "Finished section 3/4: Limits"),
    ev("SectionWriter", "done", "Finished section 4/4: Outlook"),
    ev("Compiler", "start", "Assembling sections"),
    ev("Critique", "start", "Critiquing"),
    ev("Critique", "done", "Score 8/10"),
]


def test_progress_never_goes_backwards_and_ends_complete():
    tracker, seen = RunTracker(), []
    for event in RUN:
        tracker.feed(event)
        seen.append(tracker.progress())
    assert seen == sorted(seen)
    assert tracker.progress() > 0.99
    assert all(state == DONE for state in tracker.state.values())


def test_parallel_search_slots_follow_each_agent():
    tracker = RunTracker()
    for event in RUN[:12]:
        tracker.feed(event)
    assert tracker.slots("search") == [DONE, DONE, FAILED]
    assert tracker.state["search"] == DONE  # every slot is final, even the failed one
    assert tracker.detail("search") == "3 agents finished"


def test_search_detail_while_running():
    tracker = RunTracker()
    for event in RUN[:10]:
        tracker.feed(event)
    assert tracker.state["search"] == WORKING
    assert tracker.detail("search") == "1 of 3 done"


def test_writers_fill_in_as_sections_finish():
    tracker = RunTracker()
    for event in RUN[:18]:
        tracker.feed(event)
    assert tracker.slots("write") == [DONE, WORKING, WORKING, WORKING]
    assert tracker.detail("write") == "1 of 4 written"


def test_starting_a_later_step_closes_earlier_ones():
    tracker = RunTracker()
    tracker.feed(ev("Critique", "start", "Critiquing"))
    assert tracker.state["plan"] == DONE
    assert tracker.state["write"] == DONE
    assert tracker.state["critique"] == WORKING


def test_skipped_critique_still_completes():
    tracker = RunTracker()
    tracker.feed(ev("Critique", "start", "Critiquing"))
    tracker.feed(ev("Critique", "error", "Critique skipped", "warn"))
    assert tracker.state["critique"] == DONE


def test_unrelated_events_are_ignored():
    tracker = RunTracker()
    tracker.feed(ev("Memory", "write", "plan saved"))
    tracker.feed(ev("Search", "start", "no subtask id here"))
    assert tracker.progress() == 0.0
    assert tracker.state["plan"] == WAITING
