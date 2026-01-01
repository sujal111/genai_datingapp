"""
Wavelength AI Dating Agent - Complete MVP
Single file implementation using LangGraph and Anthropic Claude
"""

import os
import json
from typing import TypedDict, Annotated, Literal
from datetime import datetime
import operator

from langgraph.graph import StateGraph, END
from anthropic import Anthropic

# ============================================================================
# STATE DEFINITION
# ============================================================================

class DatingProfileState(TypedDict):
    """Complete state for the dating profile conversation"""
    messages: Annotated[list, operator.add]
    current_stage: str
    
    # Warmup data
    outfit_preference: str
    communication_style: str
    planning_style: str
    food_photo_habit: str
    exploration_style: str
    
    # Psychological profiling
    quote1_word: str
    quote2_word: str
    spirit_animal: str
    
    # Hard questions
    cheating_past_ok: str
    therapy_healing_ok: str
    smoking_drinking_ok: str
    love_imbalance_ok: str
    
    # Basics
    full_name: str
    gender: str
    dob: str
    location: str
    height: str
    height_preference: str
    religion: str
    religious_practice: str
    religious_preference: str
    age_range: str
    
    # Professional
    college: str
    work_history: str
    current_role: str
    
    # Dating intent
    dating_intention: str
    dating_why: str
    
    # Interests
    date_ideas: str
    interesting_facts: str
    
    # Preferences
    dont_show_me: str
    my_red_flags: str
    
    # Profile
    linkedin_url: str
    ideal_match_summary: str
    
    # Flow control
    warmup_questions_asked: int
    waiting_for_input: bool


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def call_claude(messages: list, system_prompt: str = "") -> str:
    """Call Claude API with messages"""
    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        system=system_prompt if system_prompt else "You are Wave, a warm, friendly AI dating assistant. You speak casually with lowercase text and occasional emojis. You're empathetic, fun, and great at making people comfortable.",
        messages=messages
    )
    
    return response.content[0].text


# ============================================================================
# NODE FUNCTIONS
# ============================================================================


def warmup_node(state: DatingProfileState) -> dict:
    """Handle warmup questions - fun, light questions"""
    questions = [
        "perfect! let's warm up with something fun - no overthinking, okay?\n\nyour outfit pick for your first wavelength date - red outfit or a beige one?",
        "nice vibe! voice note fights or long text essays?",
        "interesting 😉 excel trip planner or just tell me the dates?",
        "love that energy! snap a pic before the first bite or say 'who cares, i'm eating'?",
        "nice! day 2 in a new city - same amazing restaurant of day 1 or hunt for a new gem?"
    ]
    
    questions_asked = state.get("warmup_questions_asked", 0)
    
    # If we haven't asked the first question yet, ask it
    if questions_asked == 0 and (not state.get("messages") or state["messages"][-1]["role"] != "assistant"):
        state["messages"] = state.get("messages", [])
        state["messages"].append({
            "role": "assistant",
            "content": questions[0]
        })
        state["warmup_questions_asked"] = 1
        state["waiting_for_input"] = True
        return state
    
    # Process user's response if available
    if state.get("messages") and state["messages"][-1]["role"] == "user":
        user_response = state["messages"][-1]["content"]
        
        # Store the response based on question number
        if questions_asked == 1:
            state["outfit_preference"] = user_response
        elif questions_asked == 2:
            state["communication_style"] = user_response
        elif questions_asked == 3:
            state["planning_style"] = user_response
        elif questions_asked == 4:
            state["food_photo_habit"] = user_response
        elif questions_asked == 5:
            state["exploration_style"] = user_response
        
        # If we've processed all warmup questions, move to PSYCHOLOGICAL
        if questions_asked >= len(questions):
            state["current_stage"] = "psychological"  # CHANGED FROM "hard_questions"
            state["waiting_for_input"] = False
            return state
        
        # Ask next question
        state["messages"].append({
            "role": "assistant",
            "content": questions[questions_asked]
        })
        state["warmup_questions_asked"] = questions_asked + 1
        state["waiting_for_input"] = True
    
    return state


def hard_questions_node(state: DatingProfileState) -> DatingProfileState:
    """Ask uncomfortable but important dating questions"""
    
    # Check what we need to collect next
    last_user_msg = None
    if state.get("messages") and state["messages"][-1]["role"] == "user":
        last_user_msg = state["messages"][-1]["content"]
    
    # Ask for full name
    if not state.get("full_name"):
        if last_user_msg:
            state["full_name"] = last_user_msg
            # Continue to next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "cool. before we dive in - what should i call you (full name please)?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Ask for gender
    if not state.get("gender"):
        if last_user_msg and state.get("full_name"):
            state["gender"] = last_user_msg
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "and you identify as? - male or female?"
            })
            state["waiting_for_input"] = True
            return state
    
    # First hard question
    if not state.get("cheating_past_ok"):
        if last_user_msg and state.get("gender"):
            state["cheating_past_ok"] = last_user_msg
        else:
            first_name = state['full_name'].split()[0].lower()
            state["messages"].append({
                "role": "assistant",
                "content": f"got it, {first_name}.\n\nbefore we dive into your life filters - let's have some fun uncomfortable ones. the stuff people rarely admit on a first date. you in?\n\nfirst one:\nwould you be okay dating someone who's cheated in the past - if they were upfront about it?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Second hard question
    if not state.get("therapy_healing_ok"):
        if last_user_msg and state.get("cheating_past_ok"):
            state["therapy_healing_ok"] = last_user_msg
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "interesting. that shows your stance on second chances.\n\nnext up:\ncould you be with someone who's still working through stuff in therapy - not fixed, but healing?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Third hard question
    if not state.get("smoking_drinking_ok"):
        if last_user_msg and state.get("therapy_healing_ok"):
            state["smoking_drinking_ok"] = last_user_msg
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "got it. shows empathy.\n\nwould it be a dealbreaker for you if your partner smokes/drinks but is willing to quit?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Fourth hard question
    if not state.get("love_imbalance_ok"):
        if last_user_msg and state.get("smoking_drinking_ok"):
            state["love_imbalance_ok"] = last_user_msg
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "makes sense.\n\nand be honest - if you were always the one loving more, would you stay?"
            })
            state["waiting_for_input"] = True
            return state
    
    # All questions answered - move to next stage
    state["current_stage"] = "basics"
    state["waiting_for_input"] = False
    return state





def psychological_node(state: DatingProfileState) -> DatingProfileState:
    """Psychological profiling through quote associations"""
    
    # Check what we need to collect next
    last_user_msg = None
    if state.get("messages") and state["messages"][-1]["role"] == "user":
        last_user_msg = state["messages"][-1]["content"]
    
    # Quote 1
    if not state.get("quote1_word"):
        if last_user_msg:
            state["quote1_word"] = last_user_msg
            # Don't return - continue to check if we should ask next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "okay, now something a little different - i'll share a quote, and three words with it. just tell me which of the three feels most connected to the quote for you. no right or wrong, just instinct.\n\n\"you only lose what you cling to.\" - buddha.\n\ndoes 'freedom', 'attachment', or 'acceptance' hit hardest?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Quote 2
    if not state.get("quote2_word"):
        if last_user_msg and state.get("quote1_word"):
            state["quote2_word"] = last_user_msg
            # Don't return - continue to show spirit animal
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "interesting. that says a lot about how you see the world.\n\nokay, next one!\n\n\"we see the world not as it is, but as we are.\" - anaïs nin.\n\ndoes 'projection', 'perception', or 'bias' hit hardest?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Spirit animal - show after collecting both quotes
    if not state.get("spirit_animal"):
        # We should only reach here if both quotes are collected
        state["spirit_animal"] = "fox 🦊"
        state["messages"].append({
            "role": "assistant",
            "content": f"ah, {state['quote2_word']}. i see how you process the world.\n\nyour spirit animal is definitely the {state['spirit_animal']} - quick, adaptable, and perceptive.\n\nokay. ready for the hard part now?"
        })
        state["waiting_for_input"] = True
        return state
    
    # Move to next stage (after user confirms they're ready)
    state["current_stage"] = "hard_questions"
    state["waiting_for_input"] = False
    
    return state


def basics_node(state: DatingProfileState) -> DatingProfileState:
    """Collect basic profile information"""
    
    # Get the last user message if it exists
    last_user_msg = None
    if state.get("messages") and state["messages"][-1]["role"] == "user":
        last_user_msg = state["messages"][-1]["content"]
    
    first_name = state['full_name'].split()[0].lower() if state.get('full_name') else "there"
    
    # Date of Birth
    if not state.get("dob"):
        if last_user_msg:
            state["dob"] = last_user_msg
            # Don't return, continue to next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": f"okay, let's switch gears and lock in the basics for your profile, {first_name}.\n\nwhat's your date of birth (DD-MM-YYYY)?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Location
    if not state.get("location"):
        if last_user_msg and state.get("dob"):
            state["location"] = last_user_msg
            # Don't return, continue to next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "got it. location time! what's your area, city? for example: 'hsr, bangalore'"
            })
            state["waiting_for_input"] = True
            return state
    
    # Height
    if not state.get("height"):
        if last_user_msg and state.get("location"):
            state["height"] = last_user_msg
            # Don't return, continue to next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "perfect. how tall are you (in feet / cm)? and do you have a hard height cutoff for a partner?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Religion
    if not state.get("religion"):
        if last_user_msg and state.get("height"):
            state["religion"] = last_user_msg
            # Don't return, continue to next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "noted. what's your religion or faith background and what role does it play in your life? like more spiritual or practicing?\n\nalso, any religions or faith backgrounds you'd definitely not date?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Age Range
    if not state.get("age_range"):
        if last_user_msg and state.get("religion"):
            state["age_range"] = last_user_msg
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "understood. what's your preferred age range to date? (e.g., 22-25)"
        })
        state["waiting_for_input"] = True
        return state
    
    # Basics complete
    if state["messages"] and state["messages"][-1]["role"] == "user":
        state["age_range"] = state["messages"][-1]["content"]
    state["current_stage"] = "professional"
    state["waiting_for_input"] = False
    return state


def professional_node(state: DatingProfileState) -> DatingProfileState:
    """Collect work and education background"""
    
    # Get the last user message if it exists
    last_user_msg = None
    if state.get("messages") and state["messages"][-1]["role"] == "user":
        last_user_msg = state["messages"][-1]["content"]
    
    # Work history
    if not state.get("work_history"):
        if last_user_msg:
            state["work_history"] = last_user_msg
            # Don't return, continue to next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "alright, work talk - but make it interesting 😏\n\ntell me your story from college to now - the switches, the highs, what you're building."
            })
            state["waiting_for_input"] = True
            return state
    
    # College and current role
    if not state.get("college"):
        if last_user_msg and state.get("work_history"):
            state["college"] = last_user_msg
            # Don't return, continue to next stage
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "that's cool! to get the full picture, where did you go to college? and what's your current role and company?"
            })
            state["waiting_for_input"] = True
            return state
    
    # Move to next stage
    state["current_stage"] = "dating_intent"
    state["waiting_for_input"] = False
    return state


def dating_intent_node(state: DatingProfileState) -> DatingProfileState:
    """Understand dating intentions"""
    
    # Get the last user message if it exists
    last_user_msg = None
    if state.get("messages") and state["messages"][-1]["role"] == "user":
        last_user_msg = state["messages"][-1]["content"]
    
    # If we don't have dating intention yet
    if not state.get("dating_intention"):
        if last_user_msg:
            # Store the user's response
            state["dating_intention"] = last_user_msg
            # Don't return, continue to next stage
        else:
            # Ask about dating intentions
            state["messages"].append({
                "role": "assistant",
                "content": "with what intention are you dating these days and what's the 'why' behind that? just tell me whatever is on your mind!"
            })
            state["waiting_for_input"] = True
            return state
    
    # Move to next stage
    state["current_stage"] = "interests"
    state["waiting_for_input"] = False
    return state


def interests_node(state: DatingProfileState) -> DatingProfileState:
    """Collect hobbies and date ideas"""
    
    # Get the last user message if it exists
    last_user_msg = None
    if state.get("messages") and state["messages"][-1]["role"] == "user":
        last_user_msg = state["messages"][-1]["content"]
    
    # Date ideas
    if not state.get("date_ideas"):
        if last_user_msg:
            state["date_ideas"] = last_user_msg
            # Don't return, continue to next question
        else:
            state["messages"].append({
                "role": "assistant",
                "content": "i get that! life's more fun when you and your partner vibe on hobbies.\n\nbesides the usual coffee or dinner, what are 2-3 date ideas you'd actually be excited about? like dance workshops? badminton dates? painting each other badly? 😏"
            })
            state["waiting_for_input"] = True
            return state
    
    # Interesting facts - only ask if we haven't asked yet
    if not state.get("interesting_facts") and not state.get("asked_about_facts", False):
        if last_user_msg and state.get("date_ideas"):
            state["interesting_facts"] = last_user_msg
        
        state["messages"].append({
            "role": "assistant",
            "content": "love that! if i were to introduce you to someone without mentioning your work & education, tell me some interesting things about you or what you love doing which i can mention?"
        })
        state["asked_about_facts"] = True
        state["waiting_for_input"] = True
        return state
    
    # If we have a new message and we've already asked about facts, store the facts
    if last_user_msg and state.get("asked_about_facts", False):
        state["interesting_facts"] = last_user_msg
    
    # Move to next stage
    state["current_stage"] = "filters"
    state["waiting_for_input"] = False
    return state


def filters_node(state: DatingProfileState) -> DatingProfileState:
    """Collect dealbreakers and red flags"""
    
    if not state.get("dont_show_me"):
        state["messages"].append({
            "role": "assistant",
            "content": "alright, this one's my favourite part - instead of asking who i should recommend to you, tell me who i definitely shouldn't.\n\ngive me all the tea 😛 but be as specific as possible, okay? like 'don't show me someone who's a gym freak,' 'no mba consultants please,' or 'not someone who lives on instagram.'"
        })
        state["waiting_for_input"] = True
        return state
    
    if not state.get("my_red_flags"):
        if state["messages"] and state["messages"][-1]["role"] == "user":
            state["dont_show_me"] = state["messages"][-1]["content"]
        state["messages"].append({
            "role": "assistant",
            "content": "got it! and now, be honest - what are some red flags in you? 😏 the little things someone should probably know before dating you. everyone's got a few - habits, moods, quirks, anything."
        })
        state["waiting_for_input"] = True
        return state
    
    # Filters complete
    if state["messages"] and state["messages"][-1]["role"] == "user":
        state["my_red_flags"] = state["messages"][-1]["content"]
    state["current_stage"] = "profile_completion"
    state["waiting_for_input"] = False
    return state


def profile_completion_node(state: DatingProfileState) -> DatingProfileState:
    """Finalize profile with LinkedIn and summary"""
    
    if not state.get("linkedin_url"):
        state["messages"].append({
            "role": "assistant",
            "content": "awesome. last thing, what's your linkedin profile link? (optional - just type 'skip' if you prefer)"
        })
        state["waiting_for_input"] = True
        return state
    
    # Generate ideal match summary
    if not state.get("ideal_match_summary"):
        if state["messages"] and state["messages"][-1]["role"] == "user":
            state["linkedin_url"] = state["messages"][-1]["content"]
        
        # Generate summary using Claude
        summary_prompt = f"""Based on this person's profile, write a warm 3-4 line summary of their ideal match. Be specific and personal.

Profile:
- Name: {state.get('full_name')}
- Interests: {state.get('interesting_facts')}
- Date ideas: {state.get('date_ideas')}
- Don't show me: {state.get('dont_show_me')}
- Red flags in me: {state.get('my_red_flags')}
- Dating intention: {state.get('dating_intention')}

Write in second person ('you'll vibe with someone who...'). Keep it casual and warm."""

        summary = call_claude([{"role": "user", "content": summary_prompt}])
        state["ideal_match_summary"] = summary
        
        state["messages"].append({
            "role": "assistant",
            "content": f"here's who i think you'll vibe best with:\n\n{summary}\n\nseems correct?"
        })
        state["waiting_for_input"] = True
        return state
    
    # Profile complete!
    if state["messages"] and state["messages"][-1]["role"] == "user":
        state["current_stage"] = "complete"
        state["waiting_for_input"] = False
    return state


def completion_node(state: DatingProfileState) -> DatingProfileState:
    """Final confirmation and save"""
    
    first_name = state['full_name'].split()[0] if state.get('full_name') else "there"
    
    state["messages"].append({
        "role": "assistant",
        "content": f"perfect, {first_name}! 🎉\n\nyour onboarding's all wrapped up. i'll reach out when i've got someone close to your vibe. till then, sit tight.\n\nwant to see your complete profile? (yes/no)"
    })
    
    state["current_stage"] = "end"
    state["waiting_for_input"] = True
    return state


# ============================================================================
# ROUTING FUNCTIONS
# ============================================================================

def should_continue(state: DatingProfileState) -> str:
    """Determine if we should continue or wait for input"""
    if state.get("waiting_for_input", False):
        return END
    return state.get("current_stage", "warmup")


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

# def create_dating_agent():
#     """Create the LangGraph workflow"""
    
#     workflow = StateGraph(DatingProfileState)
    
#     # Add all nodes
#     workflow.add_node("warmup", warmup_node)
#     workflow.add_node("basics", basics_node)
#     workflow.add_node("professional", professional_node)
#     workflow.add_node("dating_intent", dating_intent_node)
#     workflow.add_node("interests", interests_node)
#     workflow.add_node("filters", filters_node)
#     workflow.add_node("profile_completion", profile_completion_node)
#     workflow.add_node("complete", completion_node)
#     workflow.set_entry_point("warmup")
    
#     # Add end node
#     workflow.add_edge("complete", END)
    
#     # Add conditional edges for each node
#     for node in ["warmup", "hard_questions", "basics", "professional", 
#                 "dating_intent", "interests", "filters", "profile_completion", "complete"]:
#         workflow.add_conditional_edges(
#             node,
#             should_continue,
#             {
#                 "warmup": "warmup",
#                 "hard_questions": "hard_questions",
#                 "basics": "basics",
#                 "professional": "professional",
#                 "dating_intent": "dating_intent",
#                 "interests": "interests",
#                 "filters": "filters",
#                 "profile_completion": "profile_completion",
#                 "complete": "complete",
#                 "end": END,
#                 END: END
#             }
#         )
    
#     return workflow.compile()


def create_dating_agent():
    """Create the LangGraph workflow"""
    
    workflow = StateGraph(DatingProfileState)
    
    # Add all nodes
    workflow.add_node("warmup", warmup_node)
    workflow.add_node("psychological", psychological_node)  # ADD THIS
    workflow.add_node("hard_questions", hard_questions_node)  # ADD THIS
    workflow.add_node("basics", basics_node)
    workflow.add_node("professional", professional_node)
    workflow.add_node("dating_intent", dating_intent_node)
    workflow.add_node("interests", interests_node)
    workflow.add_node("filters", filters_node)
    workflow.add_node("profile_completion", profile_completion_node)
    workflow.add_node("complete", completion_node)
    
    workflow.set_entry_point("warmup")
    
    # Add end node
    workflow.add_edge("complete", END)
    
    # Add conditional edges for each node
    for node in ["warmup", "psychological", "hard_questions", "basics", "professional", 
                "dating_intent", "interests", "filters", "profile_completion", "complete"]:
        workflow.add_conditional_edges(
            node,
            should_continue,
            {
                "warmup": "warmup",
                "psychological": "psychological",  # ADD THIS
                "hard_questions": "hard_questions",
                "basics": "basics",
                "professional": "professional",
                "dating_intent": "dating_intent",
                "interests": "interests",
                "filters": "filters",
                "profile_completion": "profile_completion",
                "complete": "complete",
                "end": END,
                END: END
            }
        )
    
    return workflow.compile()








# ============================================================================
# MAIN CONVERSATION LOOP
# ============================================================================

def run_dating_agent():
    """Run the interactive dating agent"""
    
    print("=" * 60)
    print("✨ WAVELENGTH AI DATING AGENT - MVP DEMO ✨")
    print("=" * 60)
    print("\nWelcome! I'm Wave, your AI dating assistant.")
    print("Type 'quit' anytime to exit.\n")
    print("=" * 60)
    print()
    
    # Create the agent
    agent = create_dating_agent()
    
    # Initialize state
    state = {
        "messages": [],
        "current_stage": "warmup",
        "warmup_questions_asked": 0,
        "waiting_for_input": False,
        
        # Initialize all fields as empty
        "outfit_preference": "",
        "communication_style": "",
        "planning_style": "",
        "food_photo_habit": "",
        "exploration_style": "",
        "quote1_word": "",
        "quote2_word": "",
        "spirit_animal": "",
        "cheating_past_ok": "",
        "therapy_healing_ok": "",
        "smoking_drinking_ok": "",
        "love_imbalance_ok": "",
        "full_name": "",
        "gender": "",
        "dob": "",
        "location": "",
        "height": "",
        "height_preference": "",
        "religion": "",
        "religious_practice": "",
        "religious_preference": "",
        "age_range": "",
        "college": "",
        "work_history": "",
        "current_role": "",
        "dating_intention": "",
        "dating_why": "",
        "date_ideas": "",
        "interesting_facts": "",
        "dont_show_me": "",
        "my_red_flags": "",
        "linkedin_url": "",
        "ideal_match_summary": "",
    }
    
    # Run the conversation
    while True:
        # Run the graph
        result = agent.invoke(state)
        state = result
        
        # Display the last assistant message
        if state["messages"] and state["messages"][-1]["role"] == "assistant":
            print(f"\n🤖 Wave: {state['messages'][-1]['content']}\n")
        
        # Check if we're done
        if state.get("current_stage") == "end":
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['yes', 'y']:
                print("\n" + "=" * 60)
                print("📋 YOUR COMPLETE DATING PROFILE")
                print("=" * 60)
                
                profile = {
                    "Basic Info": {
                        "Name": state.get("full_name", ""),
                        "Gender": state.get("gender", ""),
                        "DOB": state.get("dob", ""),
                        "Location": state.get("location", ""),
                        "Height": state.get("height", ""),
                        "Religion": state.get("religion", ""),
                        "Age Range Preference": state.get("age_range", "")
                    },
                    "Professional": {
                        "College": state.get("college", ""),
                        "Work History": state.get("work_history", "")
                    },
                    "Dating Preferences": {
                        "Intention": state.get("dating_intention", ""),
                        "Ideal Date Ideas": state.get("date_ideas", ""),
                        "Interesting Facts": state.get("interesting_facts", "")
                    },
                    "Filters": {
                        "Don't Show Me": state.get("dont_show_me", ""),
                        "My Red Flags": state.get("my_red_flags", "")
                    },
                    "Ideal Match": state.get("ideal_match_summary", "")
                }
                
                print(json.dumps(profile, indent=2))
                print("\n" + "=" * 60)
                
                # Save to file
                filename = f"profile_{state.get('full_name', 'user').replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                with open(filename, 'w') as f:
                    json.dump(profile, f, indent=2)
                print(f"\n✅ Profile saved to {filename}")
            
            print("\nThanks for chatting! Good luck finding your wavelength! 💫")
            break
        
        # Get user input
        user_input = input("You: ").strip()
        
        if user_input.lower() == 'quit':
            print("\n👋 See you later!")
            break
        
        if not user_input:
            print("Please type something!")
            continue
        
        # Add user message to state
        state["messages"].append({
            "role": "user",
            "content": user_input
        })
        state["waiting_for_input"] = False


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Check for API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("❌ ERROR: ANTHROPIC_API_KEY environment variable not set!")
        print("\nPlease set it by running:")
        print("export ANTHROPIC_API_KEY='your-api-key-here'")
        exit(1)
    
    run_dating_agent()